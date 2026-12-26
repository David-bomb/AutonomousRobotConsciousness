"""Exactly the same sampled complete maps for each history ablation."""
from functools import lru_cache
import numpy as np
try:
    from .common import HERE,MOVES,legal,digest,proposals,importlib
    from .history import Footprint,evaluate,make_world
except ImportError:
    from common import HERE,MOVES,legal,digest,proposals,importlib
    from history import Footprint,evaluate,make_world
from maze.interface import Observation
route=importlib.import_module("results.RL90-2steps.inpainting.conditioned-layouts.worlds")
MODES=("raw","origin","scan","policy")

def transform(rows,orient):
    if orient&1:rows=tuple(row[::-1] for row in rows)
    if orient&2:rows=tuple(reversed(rows))
    return rows

def reflect(v,o):
    w,h=len(v.memory[0]),len(v.memory);x,y=v.position
    sx=-1 if o&1 else 1;sy=-1 if o&2 else 1
    last=None if v.last_move is None else next(k for k in MOVES if k.value==(v.last_move.value[0]*sx,v.last_move.value[1]*sy))
    return Observation(transform(v.memory,o),transform(v.window,o),(w-1-x if o&1 else x,h-1-y if o&2 else y),
        v.dx*sx,v.dy*sy,v.fuel_distance,v.repair_distance,v.fuel,v.health,last,v.moved)

def eligible(v,old,limit=6):
    seen=sum(len(row)-sum(row.count(z) for z in "?FR") for row in v.memory)
    return (v.last_move is not None and v.moved and None not in old and max(v.fuel,v.health)<100-limit and
            seen<=9+5*limit and len(legal(v))>1 and min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)<=14)

def samples(v,old,orientations,maximum=16):
    w=len(v.memory[0]);seen=set();stats=[];maps=[]
    for o in range(orientations):
        other=reflect(v,o);assert reflect(other,o)==v
        arr,count,_=proposals.draw(other,old,maximum);stats.append(count.tolist())
        for flat,style in arr:
            grid=transform(tuple(flat[i:i+w].decode() for i in range(0,len(flat),w)),o);b="".join(grid).encode()
            if b not in seen:seen.add(b);maps.append((b,o,style))
    return maps,stats

def world_fields(flat,v,old):
    env=make_world(flat,v);p=v.position;dx,dy=v.last_move.value if v.moved else (0,0);previous=p[0]-dx,p[1]-dy
    allowed=legal(v);grad=[]
    for j,key in enumerate("FR"):
        d=env._lengths[key];assert d[p]==(v.fuel_distance,v.repair_distance)[j] and (old[j] is None or d[previous]==old[j])
        values=[-9]*8
        for a in allowed:
            dx,dy=MOVES[a].value;values[a]=d[p]-d[(p[0]+dx,p[1]+dy)]
        grad.append(values)
    times=[route.fastest(env.level.grid,p,(v.fuel,v.health),phase).tolist() for phase in (0,1)]
    return times,grad

def estimate(v,old,orientations=4,limit=6):
    maps,stats=samples(v,old,orientations);foot=Footprint(v);records=[]
    for flat,o,style in maps:
        h=evaluate(flat,v,old,foot,limit)
        times,grad=world_fields(flat,v,old)
        records.append(dict(sha=digest(flat),flat=flat.decode(),orientation=o,style=style,history=h,times=times,gradients=grad))
    return dict(maps=records,stats=stats)

def summary(record,mode):
    accum=[];nphase=0
    for info in record["maps"]:
        h=info["history"]
        key={"origin":"pairs","scan":"free","policy":"matches"}.get(mode)
        if key and not h[key]:continue
        phases=sorted({q[1]%2 for q in h[key]}) if key else [0,1]
        per=[]
        for phase in phases:
            a=np.asarray(info["times"][phase]);finite=a<16000
            if finite.any():
                regret=a-min(a);opt=regret==0;soft=np.exp(-np.minimum(regret,200)/6)*finite
            else:opt=np.zeros(8);soft=np.zeros(8)
            per.append(np.vstack((finite,opt,soft,info["gradients"])))
        accum.append(np.mean(per,axis=0));nphase+=len(phases)
    return (np.mean(accum,axis=0) if accum else np.zeros((5,8))),len(accum),nphase
