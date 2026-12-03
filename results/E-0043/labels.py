"""Privileged scoring is confined to T01; predictors never import this module."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from common import (Y, RUNS, TRAIN, BASE, PINS, BlindView, MOVES, Status, Encoder,
                    append,bank,environment,initial,records,sha,write)
from maze.grid import wave


def truth(env,dist):
    remaining=2*env.health-(env.steps%2)
    length=dist[env.position]
    return int(length>env.fuel)+2*int(length>remaining),length,env.fuel,remaining


def label_case(job):
    i,row,required,traces,stages=job
    env=environment(row)
    dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    out={}
    original=sum((1 if v=="F" else 2) for v in required)
    value=truth(env,dist)
    if value[0]!=original:
        raise ValueError(f'planted classes contradict initial necessity on {row["name"]}')
    out[(i,0,0)]=(*value,original)
    for mode,tlog in traces.items():
        env.reset()
        visited=set()
        for action in tlog["moves"]:
            key=(i,mode,env.steps)
            if env.steps in stages[mode]:
                pending=sum((1 if v=="F" else 2) for v in required if v not in visited)
                out[key]=(*truth(env,dist),pending)
            env.step(MOVES[int(action)])
            x,y=env.position
            kind=env.level.grid[y][x]
            if kind in "FR":visited.add(kind)
        if (env.status.name,env.steps)!=(tlog["status"],tlog["steps"]):
            raise RuntimeError(f'{row["name"]} trace mismatch')
    return out


def labels():
    out=RUNS/"U01d";out.mkdir(parents=True,exist_ok=False)
    d=Y/"Y01D";meta=json.loads((d/"ready.json").read_text(encoding="utf-8"))
    if sha(d/"traces.jsonl")!=meta["traces"]:raise ValueError("unapproved T01 trace set")
    maps=bank(TRAIN)
    planted={r["name"]:r["kinds"] for r in records(Y/"Y01L/labels.jsonl")}
    trajectories={}
    for r in records(d/"traces.jsonl"):
        trajectories.setdefault(r["name"],{})[{"witness":1,"g05":2}[r["mode"]]]=r
    stages={i:{1:set(),2:set()} for i in range(len(maps))}
    shards={}
    for name,pin in sorted(meta["sha256"].items()):
        if sha(d/name)!=pin:raise ValueError(name)
        with np.load(d/name) as f:
            keys=list(zip(f["case"].tolist(),f["source"].tolist(),f["step"].tolist()))
        shards[name]=keys
        for i,source,step in keys:
            if source:stages[i][source].add(step)
    jobs=[(i,r,planted[r["name"]],trajectories.get(r["name"],{}),stages[i]) for i,r in enumerate(maps)]
    values={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for entry in pool.map(label_case,jobs,chunksize=8):
            values.update(entry)
    if len(values)!=meta["rows"]:raise ValueError("snapshot count mismatch")
    stats={}
    for stage in range(3):
        samples=[v for (_,s,_),v in values.items() if s==stage]
        stats[stage]=dict(rows=len(samples),classes=Counter(v[0] for v in samples),
                          original_or_remaining_matches=sum(v[0]==v[4] for v in samples))
    for name,keys in shards.items():
        a=np.array([values[k] for k in keys],np.int32)
        np.savez_compressed(out/name,actual=a[:,0],length=a[:,1],fuel_budget=a[:,2],repair_budget=a[:,3],pending=a[:,4])
    write(out/"ready.json",dict(train=PINS[TRAIN],source=sha(d/"ready.json"),rows=len(values),stats=stats,
                                sha256={p.name:sha(p) for p in out.glob("*.npz")}))


def oracle_init():
    global network
    torch.set_num_threads(1)
    network=initial()


def oracle_visit(row):
    env=environment(row);enc=Encoder(network,"off")
    dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    counts=Counter();moves=[];changed=0
    while env.status is Status.RUNNING:
        code,*_=truth(env,dist)
        counts[code]+=1
        control,options=enc.options(BlindView.observe(env.view))
        a=options[code]
        changed+=a!=control
        moves.append(str(a));env.step(MOVES[a])
    return dict(name=row["name"],family=row["family"],success=int(env.status is Status.SUCCESS),
                status=env.status.name,steps=env.steps,moves="".join(moves),changed=changed,classes=counts)


def oracle():
    out=RUNS/"U01c";out.mkdir(parents=True,exist_ok=False)
    allowed=set(json.loads((Y/"Y01L/split.json").read_text(encoding="utf-8"))["g05_held"])
    maps=[r for r in bank(TRAIN) if r["name"] in allowed]
    truth_logs={r["name"]:r for r in records(Y/"Y01D/traces.jsonl") if r["name"] in allowed and r["mode"]=="g05"}
    if len(maps)!=50 or len(truth_logs)!=50:raise ValueError("expected fifty T01 geometries")
    summary=Counter();pairs=[]
    write(out/"inputs.json",dict(train=PINS[TRAIN],g05=PINS[BASE],split=sha(Y/"Y01L/split.json"),
                                 control=sha(Y/"Y01D/traces.jsonl")))
    with ProcessPoolExecutor(max_workers=3,initializer=oracle_init) as pool:
        for r in pool.map(oracle_visit,maps):
            ref=truth_logs[r["name"]]
            control=int(ref["status"]=="SUCCESS")
            summary["maps"]+=1;summary["oracle"]+=r["success"];summary["control"]+=control
            summary["gains"]+=r["success"]>control;summary["losses"]+=r["success"]<control
            different=next((i for i,(a,b) in enumerate(zip(r["moves"],ref["moves"])) if a!=b),None)
            if different is None and len(r["moves"])!=len(ref["moves"]):
                different=min(len(r["moves"]),len(ref["moves"]))
            pairs.append(dict(name=r["name"],control=ref,privileged=r,first_different_step=None if different is None else different+1))
    for r in pairs:append(out/"comparisons.jsonl",r)
    write(out/"summary.json",summary)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("U01d","U01c"))
    if p.parse_args().stage=="U01d":labels()
    else:oracle()
