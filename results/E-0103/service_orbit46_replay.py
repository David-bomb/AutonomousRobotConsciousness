"""Воспроизвести продолжения после первого расхождения с выигрышной повёрнутой лентой."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_orbit46_bank import OUT as BANK,load
from teacher_fork_probe import choose_many
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest

OUT=HERE/"orbit46-replay"

def collect(net,cases):
    envs={}
    ends={}
    cache={}
    views={}
    for row,pos,base in cases:
        tid=row["task_id"]+"-"+str(pos)
        for a in range(8):
            sim=course.CourseRide(row)
            for cmd in base["commands"][:pos]:
                assert not sim.step(int(cmd))[1]
            v=sim.view()
            if tid not in views:views[tid]=v
            assert views[tid]==v
            ends[tid,a]=sim.step(a)[1]
            envs[tid,a]=sim
    choose_many(net,list(views.values()),cache)
    active=[k for k in envs if not ends[k]]
    while active:
        vs=[envs[k].view() for k in active]
        choose_many(net,vs,cache)
        active=[k for k,v in zip(active,vs,strict=True) if not envs[k].step(cache[v])[1]]
    data={}
    for row,pos,base in cases:
        tid=row["task_id"]+"-"+str(pos)
        v=views[tid]
        greedy=int(base["commands"][pos])
        assert cache[v]==greedy
        tapes=[envs[tid,a].record() for a in range(8)]
        assert tapes[greedy]==base
        data[tid]=dict(family=row["family"],task=row["task_id"],greedy=greedy,step=pos,rides=tapes)
    return data



@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        collector=digest(HERE/"teacher_fork_probe.py"),sources=digest(BANK/"result.json"),baseline=digest(RUNS/"native/result.json"),
        design="At each of the 143 new prefix differences on lost native train trajectories from orbit46, try all 8 actions followed by native frozen 46, verify exact baseline. Reuse 65 fully measured points. No orientation changes in policy."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    z=load()
    assert digest(BANK/"data.npz")==read(BANK/"result.json")["data"]
    with np.load(BANK/"data.npz",allow_pickle=False) as t:
        values=t["values"]
        votes=t["votes"]
    mask=values.max(1)>0
    known=z["sources"].any(1)
    new=np.where(mask&~known)[0]
    assert len(new)==143
    net=network(actor)
    hashes={}
    total=Counter()
    r=z["rewards"].copy()
    for start in range(0,len(new),10):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        indices=new[start:start+10]
        part=[]
        for k in indices:
            row=rows[z["index"][k]]
            part.append((row,int(z["step"][k]),original[row["name"]]))
        if not path.exists():course.register(path,collect(net,part))
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for k,(row,pos,base) in zip(indices,part,strict=True):
            rec=records[row["task_id"]+"-"+str(pos)]
            tapes=rec["rides"]
            assert len(tapes)==8 and rec["step"]==pos and tapes[rec["greedy"]]==base
            r[k]=[t["actual_return"] for t in tapes]
            total.update(states=1,episodes=8,commands=sum(r["steps"] for r in tapes),shared_prefix_commands=pos*8,
                baseline=base["success"],accessible=int((r[k]>0).any()),wins=int((r[k]>0).sum()))
        if start%50==0:print(start,dict(total),flush=True)
    by={}
    for key,cond in (("transfer",values>0),("agreement",votes>=2),("any",np.ones_like(values,bool))):
        good=mask&((r>0)&cond).any(1)
        by[key]=dict(states=int(good.sum()),maps=len(set(z["index"][good])),new=int((good&~known).sum()))
    assert not (r[mask,z["action"][mask]]>0).any()
    path=OUT/"returns.npz"
    if not path.exists():
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,rewards=r,orbit=values,votes=votes)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as t:assert np.array_equal(t["rewards"],r)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes,matched=by,data=digest(path)))
    print(dict(total),by,flush=True)

if __name__=="__main__":main()
