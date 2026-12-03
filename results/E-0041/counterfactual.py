"""Y01C. Compare two addresses on matched, replayed T01 training states."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
import numpy as np
import torch
from data import (BASE, TRAIN, PINS, RUNS, Encoder, BlindView, MOVES, Status, append, bank,
                  environment, initial, records, sha, write)
from policy_impl import OFFSETS, site_features


def init_worker():
    global network
    torch.set_num_threads(1)
    network=initial()


def greedy(v,enc):
    x,base,_,target=enc.guard.inputs(v)
    with torch.no_grad():
        return int(network.guard(torch.from_numpy(x),torch.from_numpy(base)).argmax()),target


def at(row,prefix):
    env=environment(row)
    visited=set()
    for symbol in prefix:
        env.step(MOVES[int(symbol)])
        x,y=env.position
        if env.level.grid[y][x] in "FR":
            visited.add(env.level.grid[y][x])
    return env,visited


def first(v,target):
    _,_,_,sites,_,dist,observed=site_features(v)
    i=int(np.flatnonzero(sites==target)[0])
    px,py=v.position;w=len(v.memory[0]);p=py*w+px
    ids=np.array([i for i,(dx,dy) in enumerate(OFFSETS)
                  if "#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx])])
    field=observed[i] if observed[i,p]<9999 else dist[i]
    return int(ids[np.argmin(field[p+OFFSETS[ids,0]+w*OFFSETS[ids,1]])])


def run_case(job):
    row,labels,witness,g05=job
    shared=next((i for i,(a,b) in enumerate(zip(witness,g05)) if a!=b),min(len(witness),len(g05)))
    last=min(150,len(g05)-1)
    points=[("shared",min(shared//2,last))]
    if shared<min(len(witness),len(g05)) and shared+1<=last:
        points.append(("off",(shared+1+last)//2))
    enc=Encoder(network,"off")
    outcomes=[]
    for group,t in points:
        prefix=g05[:t]
        a,visited=at(row,prefix)
        b,_=at(row,prefix)
        v=BlindView.observe(a.view)
        if v!=BlindView.observe(b.view) or (a.position,a.fuel,a.health,a.steps)!=(b.position,b.fuel,b.health,b.steps):
            raise RuntimeError("paired states differ")
        _,base=greedy(v,enc)
        w=len(v.memory[0])
        target=next((y*w+x for k,(x,y) in zip(labels["kinds"],labels["sites"]) if k not in visited),
                    a.level.goal[1]*w+a.level.goal[0])
        pair=[]
        for env,point in ((a,target),(b,base)):
            action=first(v,point)
            moves=[str(action)]
            env.step(MOVES[action])
            while env.status is Status.RUNNING:
                action,_=greedy(BlindView.observe(env.view),enc)
                moves.append(str(action))
                env.step(MOVES[action])
            pair.append(dict(target=int(point),first=int(moves[0]),continuation="".join(moves),
                             success=int(env.status is Status.SUCCESS),status=env.status.name))
        outcomes.append(dict(name=row["name"],group=group,shared=shared,prefix=prefix,
                             input_sha=hashlib.sha256(repr(v).encode()).hexdigest(),planted=pair[0],base=pair[1]))
    return dict(name=row["name"],shared=shared,off_available=len(points)==2,results=outcomes)


def main():
    source=RUNS/"Y01L"; d=RUNS/"Y01D"
    if sha(d/"traces.jsonl")!=json.loads((d/"ready.json").read_text(encoding="utf-8"))["traces"]:
        raise ValueError("trajectory hash changed")
    split=json.loads((source/"split.json").read_text(encoding="utf-8"))
    allowed=set(split["g05_held"])
    data={r["name"]:r for r in bank(TRAIN) if r["name"] in allowed}
    labs={r["name"]:r for r in records(source/"labels.jsonl") if r["name"] in allowed}
    traces={(r["name"],r["mode"]):r["moves"] for r in records(d/"traces.jsonl") if r["name"] in allowed}
    out=RUNS/"Y01C";out.mkdir(parents=True,exist_ok=False)
    counts={"shared":Counter(),"off":Counter()}
    jobs=[(data[name],labs[name],traces[name,"witness"],traces[name,"g05"]) for name in sorted(allowed)]
    if len(jobs)!=50:raise ValueError("expected fifty held geometries")
    write(out/"inputs.json",dict(train=PINS[TRAIN],base=PINS[BASE],split=sha(source/"split.json"),traces=sha(d/"traces.jsonl")))
    with ProcessPoolExecutor(max_workers=3,initializer=init_worker) as pool:
        for record in pool.map(run_case,jobs,chunksize=1):
            append(out/"comparisons.jsonl",record)
            for result in record["results"]:
                a,b=result["planted"],result["base"];c=counts[result["group"]]
                c["maps"]+=1;c["same_address"]+=a["target"]==b["target"];c["same_move"]+=a["first"]==b["first"]
                c["gains"]+=a["success"]>b["success"];c["losses"]+=a["success"]<b["success"]
    write(out/"result.json",counts)


if __name__=="__main__":
    main()
