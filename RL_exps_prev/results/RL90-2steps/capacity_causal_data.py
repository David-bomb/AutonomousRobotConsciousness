"""Force public route proposals once at a real early fork and replay W9 until the outcome."""
import argparse
import json
import os
import sys
from prepare_wave3 import HERE,SURVEY,ROOT,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from grouped_search import clone
from global_atlas import parent
from capacity_causal import candidate
from late_opportunities import teacher
import torch
torch.set_num_threads(1)

def collect(index,row):
    source=SURVEY/"router-trips"/(row["name"]+".0.json")
    baseline=json.loads(source.read_bytes());log=bytes.fromhex(baseline["actions"])
    assert baseline["geometry"]==row["geometry"]
    env=env_for(row);pf=pr=None;events=[];seen=set()
    for t,own in enumerate(log[:128]):
        if env.refuels and env.repairs:break
        view=env.view;pair=pf,pr
        proposal=candidate(view,pair,own)
        if proposal is not None and view.position not in seen:
            alternative,margin,x=proposal;seen.add(view.position)
            assert own==int(parent().adjust(view,pair).argmax()) and alternative!=own
            events.append((t,clone(env),own,alternative,margin,x))
        pf,pr=view.fuel_distance,view.repair_distance;env.step(MOVES[own])
    records=[]
    selected=events[:1]+([max(events[1:],key=lambda x:x[4])] if len(events)>1 else [])
    oracle=teacher.Teacher(env.level) if selected else None
    for t,child,own,a,margin,x in selected:
        values=oracle.scores(child);view=child.view;pair=view.fuel_distance,view.repair_distance
        child.step(MOVES[a]);actions=bytearray([a])
        while child.status==Status.RUNNING:
            view=child.view;move=int(parent().adjust(view,pair).argmax())
            pair=view.fuel_distance,view.repair_distance;child.step(MOVES[move]);actions.append(move)
        records.append(dict(step=t,own=own,action=a,margin=margin,features=x.tolist(),actions=actions.hex(),
             truth=[bool(values[own]<teacher.INF),bool(values[a]<teacher.INF)],outcome=child.status.name,
             steps=child.steps,repairs=child.repairs,refuels=child.refuels))
    return dict(index=index,geometry=row["geometry"],parent=baseline["outcome"],candidates=len(events),branches=records)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("start",type=int);p.add_argument("end",type=int);a=p.parse_args()
    assert 0<=a.start<a.end<=1600
    lines=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    folder=SURVEY/"capacity-causal-data";folder.mkdir(exist_ok=True)
    for i in range(a.start,a.end):
        dest=folder/f"{i:05}.json"
        if not dest.exists():
            temp=dest.with_suffix(f".{os.getpid()}.partial");temp.write_bytes(encode(collect(i,json.loads(lines[i]))));temp.replace(dest)
        if (i+1-a.start)%100==0:print(i+1,flush=True)
