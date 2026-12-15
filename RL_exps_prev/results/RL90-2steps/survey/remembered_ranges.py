"""Training-only teacher retaining gauge readings previously obtained by physical movement."""
import argparse
import json
import numpy as np
import torch
from global_atlas import HERE,parent
from clone_wave4 import SOURCE,env_for,MOVES
from composed import late_scores
from grouped_search import clone
from maze.grid import destination
from maze.environment import Status

OUT=HERE/"remembered-training"
MODES=("first","urgent2","urgent8","order2","order8")


def bounds(v,history):
    current=np.array([v.fuel_distance,v.repair_distance])
    low=np.tile(current-1,(8,1));high=np.tile(current+1,(8,1));known=np.zeros(8,bool)
    for a,move in enumerate(MOVES):
        p=destination(v.memory,v.position,move)
        if p is None:continue
        if p in history:
            known[a]=True;low[a]=high[a]=history[p];continue
        for other in MOVES:
            n=destination(v.memory,p,other)
            if n not in history:continue
            d=np.array(history[n]);low[a]=np.maximum(low[a],d-1);high[a]=np.minimum(high[a],d+1)
    return low,high,known


def action(v,base,legal,lo,hi,first,mode):
    own=int(base.argmax())
    if mode=="first":return own
    gauge=np.array([v.fuel_distance,v.repair_distance])
    slack=np.array([v.fuel,2*v.health-1])-gauge
    if mode.startswith("order"):k=first
    else:k=int(np.argmin(np.where(gauge>0,slack,10000)))
    if not gauge[k] or not 0<=slack[k]<=int(mode[-1]):return own
    possible=(lo[:,k]<gauge[k]) & legal
    sure=(hi[:,k]<gauge[k]) & legal
    available=sure if sure.any() else possible
    if not available.any() or available[own]:return own
    return int(np.where(available,base,-np.inf).argmax())


def measure(i,row):
    initial=env_for(row)
    first=int(row["health"]<row["fuel"])
    stack=[(initial,(None,None),{},bytearray(),MODES)]
    trips={};checks=0
    while stack:
        env,pair,history,log,active=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view
            base=parent().adjust(v,pair)
            history[v.position]=(v.fuel_distance,v.repair_distance)
            if late_scores(v,pair,1) is not None or max(v.health,v.fuel)>=90:
                groups={int(base.argmax()):active}
            else:
                low,high,_=bounds(v,history)
                legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
                for a in np.flatnonzero(legal):
                    p=destination(v.window,(1,1),MOVES[a]);p=(v.position[0]+p[0]-1,v.position[1]+p[1]-1)
                    truth=np.array([env._lengths[c][p] for c in "FR"])
                    assert (low[a]<=truth).all() and (high[a]>=truth).all()
                    checks+=2
                groups={}
                for mode in active:groups.setdefault(action(v,base,legal,low,high,first,mode),[]).append(mode)
            pair=v.fuel_distance,v.repair_distance
            routes=list(groups.items())
            for a,others in routes[1:]:
                sim=clone(env);sim.step(MOVES[a]);stack.append((sim,pair,dict(history),log+bytes([a]),others))
            a,active=routes[0];env.step(MOVES[a]);log.append(a)
        for mode in active:trips[mode]=dict(outcome=env.status.name,actions=log.hex(),repairs=env.repairs,refuels=env.refuels,steps=env.steps)
    return dict(index=i,geometry=row["geometry"],checked=checks,runs=trips)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=400
    torch.set_num_threads(1);rows=SOURCE.read_bytes().splitlines();OUT.mkdir(exist_ok=True)
    for i in range(a.begin,a.end):
        dst=OUT/f"{i:05}.json"
        if not dst.exists():
            record=measure(i,json.loads(rows[i]))
            tmp=dst.with_suffix(".partial");tmp.write_text(json.dumps(record,separators=(",",":")),encoding="utf8");tmp.replace(dst)
        if (i+1-a.begin)%25==0:print(i+1,flush=True)
