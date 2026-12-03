"""All legal moves at each fork, followed by stock W9 until opposite service or terminal."""
from copy import copy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import time
import numpy as np
import torch
from seq_banks import HERE,CONTACT,rows,put,sha
import seq_features as F
from contact_data import level,clone
from maze.environment import Environment,Status
from maze.grid import destination
DATA=HERE/"branches"
def step(e,a):
    v=e.view;e.step(F.MOVES[a]);x,y=e.position;c=e.level.grid[y][x]
    return (v.fuel_distance,v.repair_distance),(c if e.moved and c in "FR" else None)
def endpoint(e,kind,t):
    return dict(kind=kind or e.status.name,step=e.steps,length=e.steps-t,position=list(e.position),fuel=e.fuel,health=e.health,status=e.status.name)
def branch(root,pair,first,a,recorded=None):
    e=clone(root);t=e.steps;moves=bytearray();services=[];short=None;start=first
    while True:
        if not moves:m=a
        elif recorded is not None:m=recorded[len(moves)]
        else:m=int(F.parent.reference(e.view,pair).argmax())
        if recorded is not None:assert recorded[len(moves)]==m
        moves.append(m);pair,k=step(e,m)
        if k:services.append([e.steps,k,*e.position,e.fuel,e.health])
        if short is None and (k or e.status is not Status.RUNNING):short=endpoint(e,k,t)
        if e.status is not Status.RUNNING or (first and k and k!=first):break
        if k and not first:first=k
    return dict(action=a,moves=moves.hex(),next_event=short,long=endpoint(e,k,t),services=services,
                short_observed_before_first=start is None)

def collect(i,row,split,source,buf):
    archival=split.startswith("archive");t0=time.monotonic();lvl=level(row)
    e=Environment(lvl,health_period=2);pair=(None,None);first=None;ft=None;path=bytearray();forks=[]
    if archival:
        original=json.loads(source.read(f"initial/{i:05}.json"));early=json.loads(source.read(f"early/{i:05}.json"))
        assert original["geometry"]==early["geometry"]==row["geometry"]
        trace=bytes.fromhex(original["runs"][str(original["original"])]["actions"])
        prec={0:original["runs"],**{s["t"]:s["runs"] for s in early["forks"]}}
    else:trace=None;prec={t:None for t in (0,2+i%3,7+i%3,13+i%3)}
    while e.status is Status.RUNNING:
        t=e.steps;v=e.view
        legal=np.array([destination(v.window,(1,1),m) is not None for m in F.MOVES])
        qualifying=(t in prec if first is None else t-ft in (0,2+i%3,6+i%3,12+i%3))
        if legal.sum()>1 and qualifying:forks.append((t,clone(e),pair,first,legal))
        a=trace[t] if trace is not None else int(F.parent.reference(v,pair).argmax());path.append(a);pair,k=step(e,a)
        if first and k and k!=first:break
        if k and not first:first=k;ft=e.steps
    prefix=bytes(path);states=[]
    for t,root,pair,prior,legal in forks:
        x,mask,proof,base,ph=F.public(root.view,pair);assert np.array_equal(mask,legal)
        old=int(F.parent.reference(root.view,pair).argmax());assert old==prefix[t]
        rec=prec[t] if archival and prior is None else None
        actions={}
        for a in np.flatnonzero(legal).tolist():
            frozen=bytes.fromhex(rec[str(a)]["actions"]) if rec else prefix[t:] if a==old else None
            obs=branch(root,pair,prior,a,frozen);actions[str(a)]=obs
            if rec:obs["archived_full_outcome"]=rec[str(a)]["outcome"]
        for key,val in (("x",x.astype(np.float16)),("m",mask),("proof",proof),("q",np.clip(base,-65000,65000).astype(np.float16))):buf[key].append(val)
        states.append(dict(step=t,position=list(root.position),fuel=root.fuel,health=root.health,readings=[root.view.fuel_distance,root.view.repair_distance],
                           previous=list(pair),prior=prior,public_phase=ph,W9=old,base=int(base.argmax()),actions=actions))
    F.clear()
    return dict(geometry=row["geometry"],name=row["name"],tier=row["tier"],baseline=prefix.hex(),baseline_end=endpoint(e,k,0),states=states)
def main():
    torch.set_num_threads(1);DATA.mkdir(exist_ok=True)
    with ZipFile(CONTACT/"archived-complete-actions.zip") as source:
        for s in sys.argv[1:]:
            split,window=s.split("@");lo,hi=map(int,window.split(":"));bank=rows(split);assert hi<=len(bank) and lo%10==hi%10==0
            for off in range(lo,hi,10):
                f=DATA/f"{split}-{off:04}.json";npz=f.with_suffix(".npz")
                if f.exists():continue
                buf={k:[] for k in ("x","m","proof","q")}
                maps=[collect(i+(500 if split=="archive-val" else 0),bank[i],split,source,buf) for i in range(off,off+10)]
                with npz.open("wb") as stream:np.savez_compressed(stream,**{k:np.array(v) for k,v in buf.items()})
                put(f,dict(maps=maps,tensors=sha(npz)))
                if off%50==0:print(split,off+10,flush=True)
if __name__=="__main__":main()
