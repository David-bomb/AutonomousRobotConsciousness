"""В каких случаях достаточно одной команды из выигрышного учебного примера?"""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_orbit46 import OUT as RUNS,SOURCE
from service_orbit46_views import OUT as CACHE
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from rotation_probe import transformed
from teacher_fork_probe import choose_many

OUT=HERE/"single46"

def complete(net,items):
    cache={}
    views=[]
    sims=[]
    active=[]
    for row,tape,i,a,idx in items:
        env=course.CourseRide(row)
        for act in tape["commands"][:i]:
            assert not env.step(int(act))[1]
        views.append(env.view())
        sims.append(env)
        if not env.step(a)[1]:active.append(env)
    choose_many(net,views,cache)
    assert all(cache[v]==int(t["commands"][i])!=a for v,(_,t,i,a,_) in zip(views,items,strict=True))
    while active:
        vs=[env.view() for env in active]
        choose_many(net,vs,cache)
        active=[env for env,v in zip(active,vs,strict=True) if not env.step(cache[v])[1]]
    return [s.record() for s in sims]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"result.json")
    data=read(CACHE/"result.json")
    for d,info in [(RUNS,base),(CACHE,data)]:
        reg=read(d/"registration.json")
        assert digest(d/"registration.json")==info["registration"] and reg["actor"]==digest(actor)
        assert reg["train"]==digest(FOLDER/"train.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"result.json"),cache=digest(CACHE/"result.json"),orientation=digest(HERE/"rotation_probe.py"),collector=digest(HERE/"teacher_fork_probe.py"),
        design="Frozen CPU train-only counterfactual. Exact failed prefix, one first different command from rotated winning train record, then greedy frozen 46 at every subsequent step. Only observed successful transfer actions are tested. Unmeasured choices not labeled as failures. Preserve all outcomes separately. No policy changes at evaluation."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    net=policy(actor,"cpu")
    hashes={}
    counts=Counter()
    for file,h in data["files"].items():
        if (HERE/"verified-target.json").exists():return
        f=RUNS/Path(file).with_suffix(".json")
        assert digest(f)==base["files"][f.name] and digest(CACHE/file)==h
        records=read(f)
        path=OUT/f.name
        with np.load(CACHE/file,allow_pickle=False) as cache:
            ids,g,steps,r,won=map(cache.__getitem__,("index","g","step","r","won"))
            items=[]
            for idx,a in zip(*np.where(r>0),strict=True):
                row=rows[ids[idx]]
                k=int(g[idx])
                tape=records[row["task_id"]]["records"][k]
                row=transformed(row,k%4,k>=4) if k else row
                assert not tape["success"] and not won[idx] and tape["name"]==row["name"]
                items.append((row,tape,int(steps[idx]),int(a),int(idx)))
            if not path.exists():course.register(path,complete(net,items))
            tapes=read(path)
            hashes[path.name]=digest(path)
            returns=np.zeros_like(r)
            for rec,(row,t,i,a,j) in zip(tapes,items,strict=True):
                assert rec["name"]==row["name"] and rec["commands"][:i+1]==t["commands"][:i]+str(a)
                assert bool(rec["success"])==(rec["actual_return"]>0)
                returns[j,a]=rec["actual_return"]
                counts.update(episodes=1,commands=rec["steps"],prefix=i,success=int(rec["success"]))
            keep=returns.max(1)>0
            counts.update(states=int((~won).sum()),retained=int(keep.sum()),first=int((~won&(steps==0)).sum()),
                          first_kept=int((keep&(steps==0)).sum()),native=int((keep&(g==0)).sum()),
                          native_parents=len(set(ids[keep&(g==0)])),parents=len(set(ids[keep])))
        if int(f.stem)%80==0:print(file,dict(counts),flush=True)
    assert counts["states"]==1661 and counts["native_parents"]==105
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
