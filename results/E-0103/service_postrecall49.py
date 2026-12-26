"""Собственные продолжения агента с 49 после возврата к потерям в фазе 173."""
from collections import Counter
import sys
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from service_post48 import capture,merged,mask,GAP
from service_near48 import collect
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_orbit46 import project

from service_recover49 import OUT as TRIAL,PARENTS,TAGS
OUT=HERE/"postrecall49"

def source(tag):
    SOURCE=PARENTS[tag]
    meta=read(TRIAL/"registration.json")
    result=read(TRIAL/"result.json")
    assert result["registration"]==digest(TRIAL/"registration.json")
    assert meta["weights"][tag]==digest(SOURCE/"weights.pt")
    assert meta["train"]==digest(FOLDER/"train.json")
    root=TRIAL/tag
    assert result["results"][tag]["receipt"]==digest(root/"result.json")
    files=read(root/"result.json")["files"]
    rows=read(FOLDER/"train.json")["native"]
    assert len(set(m["task_id"]for m in rows))==len(rows)==960
    tapes=[]
    for start in range(0,960,20):
        f=root/f"{start:04d}.json"
        assert files[f.name]==digest(f)
        tapes.extend(read(f))
    assert all(t["name"]==m["name"]and "train" in t["name"]for t,m in zip(tapes,rows,strict=True))
    assert sum(t["success"]for t in tapes)==result['results'][tag]['counts']['total']['actual']
    return rows,tapes

@torch.inference_mode()
def main(tag):
    SOURCE=PARENTS[tag]
    g=0
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    root=OUT/tag
    if (HERE/"verified-target.json").exists():return
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==49
    course.register(root/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        actor_collection=digest(TRIAL/"registration.json"),baseline=digest(TRIAL/tag/"result.json"),cache=digest(HERE/"service_post48.py"),collector=digest(HERE/"service_near48.py"),helper=digest(HERE/"teacher_fork_probe.py"),
        verify=digest(HERE/"service_orbit46.py"),rotation=g,gap=GAP,tag=tag,design="Use the independently verified 49 policy from phase 173 after 8192 commands. Same native 960 train maps only. Physically try every alternative first command and on each subsequent state before the first repeated public observation at least the runner-up and all non-greedy actions within 0.50 logits, on both successful and failed routes. One change, same greedy policy from the next move onward. Replay every win from the start. No parameter updates, no assessment."))
    rows,tapes=source(tag)
    original=rows
    net=policy(actor,"cpu")
    hashes={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=root/f"{start:04d}.npz"
        if not path.exists():
            features=capture(net,rows,tapes,start)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,**features)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        if start%200==0:print("capture",start,flush=True)
    z=merged(root,hashes)
    allowed=mask(z)
    after=allowed.copy()
    assert int(allowed[z["step"]==0].sum())==960*7
    counts=Counter(states=len(z["step"]))
    reward=np.zeros_like(z["q"])
    for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        idx=np.flatnonzero(z["index"]==i)
        assert np.array_equal(z["step"][idx],np.arange(len(idx)))
        if tape["success"]:
            assert len(idx)==tape["steps"]
            reward[idx[-1],z["action"][idx[-1]]]=tape["actual_return"]
        f=root/f"{i:04d}.json.gz"
        if not f.exists():
            records=collect(net,row,tape,z["step"][idx],after[idx])
            tmp=f.with_suffix(".tmp")
            obj=dict(task=row["task_id"],records=records)
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        saved=json.loads(gzip.decompress(f.read_bytes()))
        assert saved["task"]==row["task_id"]
        rec=saved["records"]
        assert [x[:2]for x in rec]==np.argwhere(allowed[idx]).tolist()
        seen=set()
        kind="retain" if tape["success"] else "rescue"
        for step,a,t in rec:
            assert t["name"]==row["name"] and t["commands"].startswith(tape["commands"][:step]+str(a))
            assert t["steps"]==len(t["commands"])
            assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
            reward[idx[step],a]=t["actual_return"]
            counts.update(alternatives=1,commands=t["steps"],shared_prefix=step,wins=t["success"])
            counts.update({kind+"_attempt":1,kind+"_win":t["success"],kind+"_later_win":int(step>0)*t["success"]})
            counts.update(new_alternatives=1,new_commands=t["steps"]-step)
            if t["success"]:
                seen.add(step)
                projected=project(original[i],t,g)
                assert projected["success"]
                if not g:assert projected==t
        counts.update(maps=1,original=tape["success"])
        counts.update({kind+"_parents":int(bool(seen)),kind+"_first":int(0 in seen),kind+"_later":int(any(seen))})
        if i%50==0:print(g,i,dict(counts),flush=True)
    assert counts["maps"]==960 and counts["alternatives"]==int(allowed.sum()) and counts["original"]==sum(t['success']for t in tapes)
    assert np.count_nonzero(reward)==counts['original']+counts["wins"]
    f=root/"returns.npy"
    if not f.exists():
        tmp=root/"writing.npy"
        np.save(tmp,reward)
        tmp.replace(f)
    assert np.array_equal(reward,np.load(f,allow_pickle=False))
    course.register(root/"result.json",dict(registration=digest(root/"registration.json"),counts=counts,files=hashes,data=digest(f)))
    assert torch.equal(verified(tag)[1][2],torch.from_numpy(reward))
    print(dict(counts),flush=True)

def verified(tag):
    SOURCE=PARENTS[tag]
    folder=OUT/tag
    rows,tapes=source(tag)
    rec=read(folder/"result.json")
    reg=read(folder/"registration.json")
    assert rec["registration"]==digest(folder/"registration.json") and reg["code"]==digest(Path(__file__))
    assert reg["actor"]==digest(SOURCE/"weights.pt") and reg["train"]==digest(FOLDER/"train.json")
    assert rec["data"]==digest(folder/"returns.npy")
    for f,h in rec["files"].items():assert digest(folder/f)==h
    assert reg["tag"]==tag and reg["baseline"]==digest(TRIAL/tag/"result.json")
    data=merged(folder,rec["files"])
    valid=torch.as_tensor(mask(data))
    z={k:torch.from_numpy(v)for k,v in data.items()}
    a=z["action"]
    idx=z["index"]
    b=torch.where(z["step"]==0)[0]
    assert torch.equal(idx[b],torch.arange(960))
    assert torch.equal(z["step"],torch.arange(len(idx))-b[idx])
    r=torch.from_numpy(np.load(folder/"returns.npy",allow_pickle=False))
    end=torch.cat((b[1:]-1,torch.tensor([len(idx)-1])))
    expected=torch.tensor([p["actual_return"]for p in tapes])
    base=torch.zeros_like(r)
    base[end,a[end]]=expected
    diff=r-base
    assert (diff>=0).all() and (r<=1.).all() and not diff[~valid].any()
    assert int((diff>0).sum())==rec["counts"]["wins"] and torch.equal(z["won"]>0,expected[idx]>0)
    diff[z["won"]>0]=0
    return z,(a,b[idx],r),base+diff

if __name__=="__main__":
    assert sys.argv[1:] and all(t in TAGS for t in sys.argv[1:])
    for tag in sys.argv[1:]:main(tag)
