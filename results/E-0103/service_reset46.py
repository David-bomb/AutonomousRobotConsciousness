"""Перенести старт на первую и ближайшую к услуге посещённые развилки. Только train."""
from collections import Counter
import copy
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_stuck_profile import degrees
from service_leaf_training import policy
from teacher_fork_probe import choose_many
from frontier_data import FOLDER,shape,register_row
from protocol import HERE,course,read,digest,identity
from maze.grid import wave

OUT=HERE/"reset46"
KINDS=("first","station")

def candidates(row,tape):
    env=course.CourseRide(row)
    forks={}
    seen=set()
    for j,c in enumerate(tape["commands"]):
        view=env.view()
        if view in seen:break
        seen.add(view)
        x,y=view.position
        if row["grid"][y][x]=="." and degrees(view)>=3 and view.position not in forks:
            distances=[v for v in (view.fuel_distance,view.repair_distance) if v is not None]
            if distances:forks[view.position]=(j,min(distances))
        assert env.step(int(c))[1]==(j+1==tape["steps"])
    return forks

def move(row,p,key):
    grid=tuple(row["grid"])
    start=course.locate(grid,"A")
    goal=course.locate(grid,"B")
    board=[list(line) for line in grid]
    board[start[1]][start[0]]="."
    assert board[p[1]][p[0]]=="."
    board[p[1]][p[0]]="A"
    dist=next(d for q,d,_ in wave(grid,[goal]) if q==p)
    updated=dict(row,name=row["name"]+"-restart-"+key,parent=row["name"],grid=["".join(line) for line in board],shortest=dist)
    variant=register_row(updated)
    if variant is None:return
    assert shape(variant["grid"])==row["geometry"] and identity(variant)==variant["task_id"]
    assert variant["fuel"]==row["fuel"] and variant["health"]==row["health"]
    assert all(l.replace("A",".")==v.replace("A",".") for l,v in zip(row["grid"],variant["grid"],strict=True))
    return variant

def prepare(rows,base):
    path=OUT/"starts.json"
    if path.exists():return read(path)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    seen={x["task_id"] for x in rows}
    assert len(seen)==960
    selected=[]
    stats=Counter()
    for i,row in enumerate(rows):
        if (HERE/"verified-target.json").exists():return
        assert row["geometry"] not in excluded
        forks=candidates(row,base[row["name"]])
        stats["candidates"]+=len(forks)
        for key in KINDS:
            def priority(p):
                step,service=forks[p]
                return (step,service) if key=="first" else (service,step)
            for p in sorted(forks,key=priority):
                s=move(row,p,key)
                if s is None:
                    stats["unreachable"]+=1
                    continue
                assert s["task_id"] not in seen
                seen.add(s["task_id"])
                j,d=forks.pop(p)
                selected.append(dict(row=s,index=i,kind=key,step=j,distance=d))
                stats[key]+=1
                break
    course.register(path,dict(samples=selected,stats=stats))
    print("prepared",dict(stats),flush=True)
    return read(path)

def collect(net,batch):
    envs=[]
    active=[]
    cache={}
    views=[]
    for info in batch:
        row=info["row"]
        env=course.CourseRide(row)
        view=env.view()
        assert degrees(view)>=3 and view.last_move is None and view.moved is None
        assert min(v for v in (view.fuel_distance,view.repair_distance) if v is not None)==info["distance"]
        assert env.shortest==row["feasible_length"]
        views.append(view)
        group=[]
        for a in range(8):
            sim=copy.deepcopy(env)
            assert sim.view()==view
            if not sim.step(a)[1]:active.append(sim)
            group.append(sim)
        envs.append(group)
    choose_many(net,views,cache)
    while active:
        vs=[env.view() for env in active]
        choose_many(net,vs,cache)
        active=[env for env,v in zip(active,vs,strict=True) if not env.step(cache[v])[1]]
    return [dict(task=info["row"]["task_id"],greedy=cache[v],rides=[e.record() for e in group]) for info,v,group in zip(batch,views,envs,strict=True)]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(RUNS/"registration.json")["actor"]==digest(actor)
    assert base["registration"]==digest(RUNS/"registration.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),register=digest(HERE/"frontier_data.py"),degrees=digest(HERE/"service_stuck_profile.py"),
        collector=digest(HERE/"teacher_fork_probe.py"),
        design="From native training greedy 46 take the first visited floor junction with >=3 exits after leaving origin, then distinct junction of lowest published service distance. Recreate level with A moved, no other changes. Exclude physically unreachable starts. Validate original train-only geometry separation. Fresh session, actual empty previous-command inputs. Try every initial command then continue with the same frozen policy. No input or deployment changes."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    manifest=prepare(rows,original)
    if manifest is None:return
    net=policy(actor,"cpu")
    hashes={}
    counts={k:Counter() for k in KINDS}
    samples=manifest["samples"]
    for start in range(0,len(samples),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=samples[start:start+16]
        if not path.exists():course.register(path,collect(net,part))
        hashes[path.name]=digest(path)
        for info,result in zip(part,read(path),strict=True):
            row=info["row"]
            assert result["task"]==identity(row)
            rides=result["rides"]
            assert len(rides)==8
            for a,t in enumerate(rides):
                assert t["name"]==row["name"] and t["commands"].startswith(str(a)) and t["shortest"]==row["feasible_length"]
            n=sum(t["success"] for t in rides)
            counts[info["kind"]].update(starts=1,positive=int(n>0),wins=n,greedy=rides[result["greedy"]]["success"],
                commands=sum(t["steps"] for t in rides),episodes=8)
        if start%160==0:print(start,{k:dict(v) for k,v in counts.items()},flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes,manifest=digest(OUT/"starts.json")))
    print({k:dict(v) for k,v in counts.items()},flush=True)

if __name__=="__main__":main()
