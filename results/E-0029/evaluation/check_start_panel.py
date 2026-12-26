"""Rebuild initial T00 observations from static fields, without running a trajectory."""
import json
from pathlib import Path
import sys
import torch
import numpy as np

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
sys.path[:0]=[str(arm/"start"),str(arm.parent/"E-0018"),str(arm.parents[1])]
from policy_impl import load_policy
from policy import BlindView
from maze.grid import cell, wave
from maze.levels import Level
from maze.memory import CellMemory

torch.set_num_threads(1)
read=lambda path:json.loads(path.read_bytes())
first=next(v for line in (r/"O10-updates.jsonl").read_bytes().splitlines() if (v:=json.loads(line))["norm"]>0)["update"]
old=load_policy(r/f"O10-live-{first:02}.pt")
new=load_policy(r/f"O10-u{first:02}.pt")
cases={v["name"]:v for row in (arm.parent/"E-0020/train-extra/train.jsonl").read_bytes().splitlines() if (v:=json.loads(row))}
registered=read(r/"O08d-split.json")["rl"]
collected=[]
with torch.inference_mode():
    for i,name in enumerate(registered):
        t=cases[name]
        level=Level.parse("\n".join([name,f'{t["fuel"]} {t["health"]}',*t["grid"]]))
        x,y=level.start
        h,w=len(level.grid),len(level.grid[0])
        stations={(i,j):c for j,row in enumerate(level.grid) for i,c in enumerate(row) if c in "FR"}
        window=tuple("".join(cell(level.grid,i,j) for i in range(x-1,x+2)) for j in range(y-1,y+2))
        memory=CellMemory(w,h,stations).update((x,y),window)
        ds={"F":None,"R":None}
        for q,d,_ in wave(level.grid,[level.start]):
            key=stations.get(q)
            if key is not None and ds[key] is None: ds[key]=d
        view=BlindView(memory,window,level.start,level.goal[0]-x,level.goal[1]-y,ds["F"],ds["R"],None,None)
        a,b,raw=old.proposer.proposal(view)
        if raw is not None:
            data=torch.from_numpy(raw)
            margins=np.array([float(m(data)-m.threshold) for m in (old.net,new.net)])
            prob=.2+.6/(1+np.exp(-margins/.25))
            collected.append(dict(name=name,in_batch=i//32+1==first,change=float(abs(prob[1]-prob[0])),
                  flipped=bool((margins[0]>0)!=(margins[1]>0))))
expected=read(r/"O10m-summary.json")
batch=[row for row in collected if row["in_batch"]]
summary=dict(maps=len(registered),step=first,disputes=len(collected),batch_disputes=len(batch),
             total_flips=sum(x["flipped"] for x in collected),first_batch_flips=sum(x["flipped"] for x in batch),
             all_max_probability_change=max(x["change"] for x in collected),batch_max_probability_change=max(x["change"] for x in batch))
assert all(abs(expected[k]-v)<1.e-6 for k,v in summary.items())
with (arm/"evaluation/start-panel.json").open("x",encoding="utf-8") as file:
    json.dump(dict(summary=summary,observations=collected),file,indent=2)
print(summary)
