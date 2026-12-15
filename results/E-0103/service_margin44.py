"""Сравнить последствия первой и наименее уверенной развилки в реальной учебной ленте."""
from collections import Counter,defaultdict
from pathlib import Path
import torch

from service_cycle44 import collect, LEADER, RUNS
from service_stuck_profile import degrees
from train_policy_drift import network
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode

OUT=HERE/"margin44"

def pick(net,row,tape):
    ride=course.CourseRide(row)
    states={}
    seen=set()
    for i,cmd in enumerate(tape["commands"]):
        v=ride.view()
        if v in seen:
            assert not tape["success"]
            break
        seen.add(v)
        if degrees(v)>=3:states[i]=encode(v)
        assert ride.step(int(cmd))[1]==(i+1==len(tape["commands"]))
    else:assert ride.record()==tape
    gaps={}
    ids=list(states)
    for start in range(0,len(ids),32):
        idx=ids[start:start+32]
        q=net(*batch([states[i] for i in idx],"cpu"))
        top=q.topk(2).values
        assert q.argmax(1).tolist()==[int(tape["commands"][i]) for i in idx]
        gaps.update(zip(idx,(top[:,0]-top[:,1]).tolist(),strict=True))
    positions={}
    if ids:
        first=ids[0]
        closest=min(ids,key=gaps.get)
        positions[first]=["first"]
        positions.setdefault(closest,[]).append("uncertain")
    return dict(count=len(states),success=tape["success"],positions=positions,gap={i:gaps[i] for i in positions})

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=LEADER/"weights.pt"
    base=read(RUNS/"leader/result.json")
    assert read(RUNS/"leader/registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"leader/result.json"),collector=digest(HERE/"service_cycle44.py"),
        design="All 960 native training episodes. Before the first repeated view, among public windows with at least three physically moving actions, take the earliest, and the earliest minimizing top1 - top2 of frozen greedy logits over all eight actions. Evaluate real full prefix, all eight actions and frozen greedy continuation. No filters based on outcomes. No interventions at inference."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"leader"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    assert len(original)==960
    rows=read(FOLDER/"train.json")["native"]
    assert all("train" in row["name"] for row in rows)
    net=network(actor)
    cases=[]
    for i in range(0,len(rows),32):
        if (HERE/"verified-target.json").exists():return
        path=OUT/"choices"/f"{i:04d}.json"
        part=rows[i:i+32]
        if not path.exists():course.register(path,{row["task_id"]:pick(net,row,original[row["name"]]) for row in part})
        records=read(path)
        for row in part:
            tid=row["task_id"]
            z=records[tid]
            rec=original[row["name"]]
            assert z["success"]==rec["success"]
            for j,tags in z["positions"].items():cases.append((tid,row,rec,int(j),tags))
        if i%160==0:print("choices",i,len(cases),flush=True)
    locs={k:z for i in range(0,len(rows),32) for k,z in read(OUT/"choices"/f"{i:04d}.json").items()}
    assert len(locs)==960
    course.register(OUT/"locations.json",dict(profiles=locs,events=len(cases)))
    total=Counter()
    counts=defaultdict(Counter)
    saved=defaultdict(set)
    hashes={}
    for start in range(0,len(cases),8):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+8]
        if not path.exists():course.register(path,collect(net,[case[:4] for case in part]))
        records=read(path)
        hashes[path.name]=digest(path)
        for (tid,row,base,pos,tags),rec in zip(part,records,strict=True):
            rides=rec["rides"]
            assert rec["task"]==tid and len(rides)==8 and rec["step"]==pos and rides[rec["greedy"]]==base
            success=[j for j,t in enumerate(rides) if t["success"]]
            for k in tags:
                counts[k].update(states=1,won=base["success"],any_win=bool(success),savable=bool(success) and not base["success"],
                    multi_win=len(success)>1,all_win=len(success)==8,commands_before=pos)
                if success and not base["success"]:saved[k].add(tid)
            total.update(states=1,episodes=8,commands=sum(r["steps"] for r in rides),shared_prefix_commands=pos*8,
                baseline=base["success"],accessible=bool(success),wins=len(success))
        if start%160==0:print(start,dict(total),flush=True)
    total["rescued_maps"]=len(saved["first"]|saved["uncertain"])
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),locations=digest(OUT/"locations.json"),
        total=total,counts=counts,files=hashes,rescued={k:sorted(v) for k,v in saved.items()}))
    print(dict(total),dict(counts),flush=True)

if __name__=="__main__":main()
