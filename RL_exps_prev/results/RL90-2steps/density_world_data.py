"""Build paired genuine/proposed world examples strictly on 1600 spatial training geometries."""
import argparse
from functools import lru_cache
import json
import sys
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from global_atlas import parent
from layout_weights import evidence,draw,descriptor
from maze.grid import destination


@lru_cache(1)
def inputs():
    import torch
    torch.set_num_threads(1)
    return (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()


def collect(index):
    folder=SURVEY/"density-pairs";folder.mkdir(exist_ok=True);path=folder/f"{index:05}.npz"
    if path.exists():return
    row=json.loads(inputs()[index]);env=env_for(row);pair=None,None;data=[]
    full="".join(row["grid"]).replace("A",".").encode()
    for t in range(33):
        if env.status!=Status.RUNNING or env.repairs or env.refuels:break
        v=env.view;q=parent().adjust(v,pair);own=int(q.argmax())
        legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
        if t==0 or (t>=4 and legal.sum()>=2 and min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)<=14):
            args=evidence(v,pair);alternates,stats=draw(args)
            for num,(flat,style) in enumerate([(full,-1),*alternates]):
                x,pub,mask=descriptor(flat,args)
                data.append((t,num,x,pub,mask,own,legal,style,stats.copy()))
            if t:break
        pair=v.fuel_distance,v.repair_distance;env.step(MOVES[own])
    assert data
    keys=("t","num","x","public","mask","own","legal","style","draw")
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,geometry=row["geometry"],**{k:np.asarray([r[j] for r in data]) for j,k in enumerate(keys)})
    tmp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as pool:
        for j,_ in enumerate(pool.map(collect,range(2400,4000),chunksize=5)):
            if j%400==399:print(j+1,flush=True)
