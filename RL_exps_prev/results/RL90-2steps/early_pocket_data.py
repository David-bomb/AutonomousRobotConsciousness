"""Collect genuine pre-fuel W9 forks and train-only pocket labels on separate geometries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from prepare_wave3 import SURVEY
from closed_branch_pilot import source
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from early_pocket import domain,features,pocket_bits
from global_atlas import parent
from maze.grid import destination


def collect(i):
    import torch
    torch.set_num_threads(1)
    out=SURVEY/"early-pocket-data"/f"{i:05}.npz";out.parent.mkdir(exist_ok=True)
    if out.exists():return
    row=json.loads(source()[i]);env=env_for(row);history=(None,None);candidates={}
    rng=np.random.default_rng(291147501+i)
    for step in range(128):
        if env.refuels or env.status!=Status.RUNNING:break
        v=env.view;q=parent().adjust(v,history);a=int(q.argmax())
        key=(v.position,history,v.fuel,v.health)
        if domain(v) and key not in candidates and sum(destination(v.window,(1,1),m) is not None for m in MOVES)>=2:
            candidates[key]=(rng.random(),step,v,history)
        history=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
    selected=sorted(candidates.values(),key=lambda x:x[0])[:5]
    flat="".join(row["grid"]).replace("A",".").encode()
    w,h=len(row["grid"][0]),len(row["grid"]);goal=flat.index(b"B")
    xs=[];labels=[];legals=[];owns=[];steps=[]
    for _,step,v,pair in selected:
        x,legal,own,n=features(v,pair);p=v.position[1]*w+v.position[0]
        y=pocket_bits(flat,w,h,goal,p);assert not (y[~legal]>0).any()
        xs.append(x);labels.append(y);legals.append(legal);owns.append(own);steps.append(step)
    tmp=out.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle,geometry=row["geometry"],index=i,eligible=len(candidates),
                            x=np.asarray(xs,np.float32),legal=np.asarray(legals,bool),y=np.asarray(labels,np.uint8),
                            own=np.asarray(owns,np.uint8),steps=np.asarray(steps,np.int16))
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for k,_ in enumerate(pool.map(collect,range(1600,4000),chunksize=4)):
            if k%400==399:print(k+1,flush=True)
