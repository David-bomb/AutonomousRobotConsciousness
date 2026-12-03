"""Physical sibling actions followed by the same frozen wave9 until first actual contact or terminal."""
import ctypes as ct
from copy import copy
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile
import contact_policy as pol
from contact_banks import HERE,OLD,RUN,rows,put,sha
import numpy as np
import torch
from maze.environment import Environment,Status
from maze.levels import Level
from maze.grid import destination
DATA=HERE/"branches";STRIDE=25
TEACH=ct.CDLL(str(RUN/"margins/arrival-margin/margin_teacher.dll"))
TEACH.setup.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
TEACH.requirements.argtypes=[np.ctypeslib.ndpointer(np.int16)]
TEACH.labels.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]
def level(r):return Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
def clone(e):
    v=copy(e);v._memory=copy(e._memory);return v
def step(e,a):
    v=e.view;e.step(pol.MOVES[a]);return v.fuel_distance,v.repair_distance
def legal(v):return np.array([destination(v.window,(1,1),a) is not None for a in pol.MOVES],bool)
def finished(e):return e.status is not Status.RUNNING or bool(e.refuels or e.repairs)
def init(row):
    lvl=level(row);grid="".join(row["grid"]);w=len(row["grid"][0])
    sites=[divmod(i,w)[::-1] for c in "FR" for i,v in enumerate(grid) if v==c]
    assert TEACH.setup(grid.encode(),w,len(row["grid"]))==0
    need=np.empty((4,2),np.int16);TEACH.requirements(need)
    return Environment(lvl,health_period=2),sites,need
def label(e,sites,need,t,actions):
    contact=e.position in sites and (e.refuels or e.repairs)
    j=sites.index(e.position) if contact else -1
    kind="F" if 0<=j<2 else "R" if j>=2 else e.status.name
    stock=e.health if kind=="F" else e.fuel if kind=="R" else None
    req=int(need[j,e.steps%2]) if j>=0 else None
    assert e.steps-t==len(actions) and (contact or e.status is not Status.RUNNING)
    return dict(action=actions[0],moves=actions.hex(),length=len(actions),kind=kind,site=j,position=list(e.position),
        fuel=e.fuel,health=e.health,nonrenewed=stock,required=req if req is not None and req<9999 else None,
        surplus=stock-req if req is not None else None,viable=bool(stock>=req) if req is not None else kind=="SUCCESS",
        post_status=e.status.name)
def record_state(e,pair,row,sites,need,baseline,bag,archive=None,validate=False):
    v=e.view;state,mask,pr,q,nearest,order=pol.public(v,pair);assert np.array_equal(mask,legal(v))
    l=e.steps;x,y=e.position;w=len(e.level.grid[0])
    truth=np.empty((8,5,4),np.int16);TEACH.labels(x+w*y,e.fuel,e.health,l,truth)
    grads=np.ones((8,2),np.int8);runs={}
    for a in np.flatnonzero(mask).tolist():
        b=clone(e);pair2=step(b,a);actions=bytearray([a]);forced=bytes.fromhex(archive[str(a)]["actions"]) if archive else b""
        if archive:assert forced[0]==a
        grads[a]=[1+b.view.fuel_distance-v.fuel_distance,1+b.view.repair_distance-v.repair_distance]
        while not finished(b):
            if archive:
                m=forced[len(actions)]
                if validate:assert int(pol.reference(b.view,pair2).argmax())==m
            else:m=int(pol.reference(b.view,pair2).argmax())
            actions.append(m);pair2=step(b,m)
        out=label(b,sites,need,l,actions)
        if archive:out.update(full_outcome=archive[str(a)]["outcome"],full_length=len(forced),full_action_sha256=sha256(forced).hexdigest())
        if out["site"]>=0:
            ora=int(truth[a,out["site"],0]);assert 1<=ora<=len(actions)
        else:ora=None
        out["oracle_same_site"]=ora
        out["nearest_gradient"]=grads[a].tolist()
        runs[str(a)]=out
    assert set(runs)=={str(a) for a in np.flatnonzero(mask)}
    for key,value in (("x",state.astype(np.float16)),("mask",mask),("pr",pr),("gradient",grads),("q",np.clip(q,-65500,65500).astype(np.float16))):
        bag[key].append(value)
    return dict(step=l,position=[x,y],fuel=e.fuel,health=e.health,readings=[v.fuel_distance,v.repair_distance],previous=list(pair),
        selected=int(q.argmax()),baseline_prefix=baseline.hex(),original_first="F" if row["fuel"]<row["health"] else "R",actions=runs)

def collect(i,row,split,bag,archives):
    e,sites,need=init(row);pair=(None,None);states=[];prefix=bytearray()
    if split=="archived":
        name=f"{i:05}.json";initial=json.loads(archives[0].read(name));early=json.loads(archives[1].read(name))
        assert row["geometry"]==initial["geometry"]==early["geometry"]
        trace=bytes.fromhex(initial["runs"][str(initial["original"])]["actions"])
        forks={0:initial["runs"],**{r["t"]:r["runs"] for r in early["forks"]}}
    else:
        trace=None;forks={};offset=i%3
        times={0,1+offset,4+offset,8+offset,13+offset,19+offset}
    while not finished(e):
        v=e.view;t=e.steps;q=pol.reference(v,pair);a=int(q.argmax())
        if trace is not None:
            assert a==trace[t],(row["name"],t,a,trace[t])
            pick=t in forks
        else:pick=t in times and legal(v).sum()>1
        if pick:states.append(record_state(e,pair,row,sites,need,prefix,bag,forks.get(t),split=="archived" and i%37==0))
        prefix.append(a);pair=step(e,a)
    if trace is not None:assert all(k<e.steps for k in forks)
    pol.public.cache_clear();pol.ancestor.features.cache_clear();pol.ancestor.margin.observation.cache_clear();pol.ancestor.reference.cache_clear()
    return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],family=row["family"],wave9_to_first=prefix.hex(),states=states)

def main():
    torch.set_num_threads(1);DATA.mkdir(exist_ok=True);start=time.monotonic()
    ar=[ZipFile(OLD/n) for n in ("initial-branch-trips.zip","early-physical-trips.zip")]
    splits=sys.argv[1:] or ["archived","fit","validation"]
    for request in splits:
        split,_,window=request.partition("@");bank=rows(split)
        lo,hi=map(int,window.split(":")) if window else (0,len(bank))
        assert 0<=lo<hi<=len(bank) and lo%STRIDE==0 and (hi%STRIDE==0 or hi==len(bank))
        for off in range(lo,hi,STRIDE):
            path=DATA/f"{split}-{off:04}.json";data=path.with_suffix(".npz")
            if path.is_file():continue
            bag={k:[] for k in ("x","mask","pr","gradient","q")}
            maps=[collect(i,bank[i],split,bag,ar) for i in range(off,min(off+STRIDE,len(bank)))]
            with data.open("wb") as f:np.savez_compressed(f,**{k:np.array(v) for k,v in bag.items()})
            put(path,dict(maps=maps,feature_sha256=sha(data)))
            if (off+STRIDE)%100==0 or off==0:print(split,off+len(maps),len(bag["x"]),round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":main()
