"""Восстановить входы сети на успешных учебных продолжениях полной проверки all46."""
import gzip
import json
from pathlib import Path
from collections import Counter
import torch
import numpy as np

from service_all46 import OUT as TRIAL,SOURCE,RUNS
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"all46-views"

def recover(net,captured,row,source,base,file_hash,path):
    unique={}
    lengths=[]
    indexes=[]
    positions=[]
    rewards=[]
    actions=[]
    commands=set()
    for pos,group in zip(source["steps"],source["records"],strict=True):
        assert group[int(base["commands"][pos])]==base
        for a,t in enumerate(group):
            if not t["success"]:continue
            assert t["commands"].startswith(base["commands"][:pos]+str(a))
            assert t["commands"] not in commands
            commands.add(t["commands"])
            env=course.CourseRide(row)
            for i,c in enumerate(t["commands"]):
                v=env.view()
                indexes.append(unique.setdefault(v,len(unique)))
                actions.append(int(c))
                assert env.step(int(c))[1]==(i+1==t["steps"])
            assert env.record()==t
            lengths.append(t["steps"])
            positions.append(pos)
            rewards.append(t["actual_return"])
    if not lengths:return
    features=[encode(v) for v in unique]
    captured.clear()
    q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
    feat=torch.cat(captured)
    captured.clear()
    changed=np.flatnonzero(q.argmax(1).numpy()[indexes]!=actions)
    assert np.array_equal(changed,np.cumsum(lengths)-lengths+positions)
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,head=feat.numpy(),index=indexes,actions=actions,positions=positions,lengths=lengths,rewards=rewards,source=file_hash)
    tmp.replace(path)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    for d in (TRIAL,RUNS):
        assert read(d/"registration.json")["actor"]==digest(actor)
    assert digest(HERE/"service_all46.py")==read(TRIAL/"registration.json")["code"]
    assert read(TRIAL/"registration.json")["train"]==digest(FOLDER/"train.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),upstream=digest(TRIAL/"registration.json"),
        design="Every positive all46 tape from original native failures. Read only finalized files, verify prefix and exact physical record by independent replay and exactly one difference from greedy as recorded. Deduplicate identical BlindView within each parent only. Finalize only after every source hash matches the complete upstream manifest."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    sources={}
    counts=Counter()
    for i,row in enumerate(rows):
        if (HERE/"verified-target.json").exists():return
        t=original[row["name"]]
        if t["success"]:continue
        f=TRIAL/f"{i:04d}.json.gz"
        if not f.exists():break
        sources[f.name]=digest(f)
        source=json.loads(gzip.decompress(f.read_bytes()))
        assert source["task"]==row["task_id"]
        path=OUT/f"{i:04d}.npz"
        count=sum(v["success"] for g in source["records"] for v in g)
        if not count:continue
        if not path.exists():recover(net,captured,row,source,t,sources[f.name],path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            assert len(z["lengths"])==count and str(z["source"])==sources[f.name]
            assert z["lengths"].sum()==len(z["actions"])==len(z["index"])
            assert np.all((z["rewards"]>=.85)&(z["rewards"]<=1))
            counts.update(episodes=count,parents=1,commands=len(z["actions"]),distinct=len(z["head"]))
        if counts["parents"]%40==0:print(path.name,dict(counts),flush=True)
    hook.remove()
    if len(sources)!=599 or not (TRIAL/"result.json").exists():
        print("partial",len(sources),dict(counts),flush=True)
        return
    record=read(TRIAL/"result.json")
    assert sources==record["files"] and counts["episodes"]==record["counts"]["wins"] and counts["parents"]==record["counts"]["parents"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),upstream=digest(TRIAL/"result.json"),counts=counts,files=hashes))
    print("complete",len(sources),dict(counts),flush=True)

if __name__=="__main__":main()
