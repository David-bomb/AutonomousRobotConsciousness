"""Жадные поездки нового лидера. Входы головы сети только на train, на dev сверка сохранённых лент."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_train47 import OUT as RUNS,SOURCE as PRIOR
from service_end46 import summarize
from service_leaf_training import policy
from retry_candidates import rides
from frontier_data import FOLDER
from protocol import DEV, HERE,SEED,course,digest,read
from policy_impl import batch,encode

SOURCE=HERE/"credit47/rescuehigh/128"
OUT=HERE/"train48"

def contrast(records,original):
    assert set(records)==set(original)
    names=set(records)
    now={n for n in names if records[n]["success"]}
    before={n for n in names if original[n]["success"]}
    return dict(n=len(names),old=len(before),new=len(now),gain=sorted(now-before),lost=sorted(before-now),
                identical=sum(records[n]==original[n] for n in names))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==48
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(PRIOR/"weights.pt")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"result.json"),rollout=digest(HERE/"retry_candidates.py"),stats=digest(HERE/"service_end46.py"),
        design="Frozen greedy candidate 48 on 960 native training geometries. Verify saved 47 and 48 dev records independently without any changes; dev never used for teaching. Cache hidden inputs only from native training rides before first repeated public state."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    counts=Counter()
    hashes={}
    features={}
    records={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=rows[start:start+20]
        if not path.exists():course.register(path,rides(net,part,0.,SEED))
        hashes[path.name]=digest(path)
        tapes=read(path)
        records.update({t["name"]:t for t in tapes})
        dest=path.with_suffix(".npz")
        if not dest.exists():
            examples=[]
            index=[]
            step=[]
            action=[]
            won=[]
            for i,(row,t) in enumerate(zip(part,tapes,strict=True),start):
                assert row["name"]==t["name"]
                sim=course.CourseRide(row)
                seen=set()
                for j,c in enumerate(t["commands"]):
                    v=sim.view()
                    if v in seen:break
                    seen.add(v)
                    examples.append(encode(v))
                    action.append(int(c))
                    index.append(i)
                    step.append(j)
                    won.append(t["success"])
                    assert sim.step(int(c))[1]==(j+1==t["steps"])
            captured=[]
            hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
            q=torch.cat([net(*batch(examples[j:j+32],"cpu")) for j in range(0,len(examples),32)])
            feat=torch.cat(captured)
            hook.remove()
            assert q.argmax(1).tolist()==action
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),action=action,index=index,step=step,won=won)
            tmp.replace(dest)
        features[dest.name]=digest(dest)
        with np.load(dest,allow_pickle=False) as t:
            counts.update(states=len(t["step"]),won=int(t["won"].sum()),parents=int((t["step"]==0).sum()))
        if start%200==0:print(start,dict(counts),flush=True)
    train=summarize(rows,records)
    assert train["total"]["unique"]==counts["states"]
    train["difference"]=contrast(records,original)
    course.register(OUT/"train.json",train)
    old={x["name"]:x for x in read(PRIOR/"dev/rides.json")}
    new={x["name"]:x for x in read(SOURCE/"dev/rides.json")}
    dev=summarize([course.enriched(row) for row in course.assess_rows("dev")],new)
    dev["difference"]=contrast(new,old)
    assert dev["total"]["won"]==48 and dev["total"]["commands"]==7721
    course.register(OUT/"dev.json",dev)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes,features=features,
        train=digest(OUT/"train.json"),dev=digest(OUT/"dev.json")))
    print([x["total"] for x in (train,dev)],flush=True)

if __name__=="__main__":main()
