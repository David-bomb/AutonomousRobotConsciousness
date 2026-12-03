"""Collect ordinary tight-fuel forks along real baseline and corrected physical prefixes."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,env_for,MOVES
from late_opportunities import advance
from fuel_walk_policy import inputs
from maze.grid import destination


def selected_states(i,row):
    route=HERE/"second-leg-data"/f"{i:05}.json"
    legs=json.loads(route.read_bytes())["arms"]
    traces=[bytes.fromhex(legs[k]["early"]) for k in ("parent","pre-recovered")]
    if i<600:
        case=json.loads((HERE/"late-opportunity-data"/route.name).read_bytes())
        traces.insert(0,bytes.fromhex(case["base"]["actions"]))
    chosen={};rng=np.random.default_rng(i+29113101)
    for seq in dict.fromkeys(traces):
        env=env_for(row);pair=(None,None);field=env._lengths["F"]
        for a in seq:
            v=env.view;slack=v.fuel-v.fuel_distance
            if v.fuel_distance and 0<=slack<=5:
                key=(v.position,v.fuel_distance,pair,v.fuel,env.refuels>0,env.repairs>0)
                if key not in chosen:
                    nbr=[destination(env.level.grid,env.position,m) for m in MOVES]
                    if sum(p is not None for p in nbr)>=2:
                        y=np.array([field.get(p,10000)<v.fuel_distance for p in nbr])
                        priority=(bool(i<600 and case["first_irreversible"]==env.steps and seq==traces[0]),rng.random())
                        chosen[key]=(priority,v,pair,y)
            pair=advance(env,a)
    return [(v,pair,target) for _,v,pair,target in sorted(chosen.values(),key=lambda r:r[0],reverse=True)[:16]]


def collect(i,row):
    f=[];mask=[];y=[];prior=[];budget=[]
    for v,pair,target in selected_states(i,row):
        x,m,legal=inputs(v,pair)
        assert target.any() and np.all(m[target,0]>0),(i,v.position,v.fuel_distance,m,target)
        from global_atlas import parent
        f.append(x);mask.append(legal);y.append(target);prior.append(int(parent().adjust(v,pair).argmax()))
        budget.append(v.fuel-v.fuel_distance)
    return dict(features=f,mask=mask,down=y,own=prior,slack=budget,geometry=row["geometry"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=2400
    torch.set_num_threads(1);rows=SOURCE.read_bytes().splitlines()
    out=HERE/"fuel-walk-data";out.mkdir(exist_ok=True)
    for i in range(a.begin,a.end):
        path=out/f"{i:05}.npz"
        if not path.is_file():
            data=collect(i,json.loads(rows[i]));tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**data);tmp.replace(path)
        if (i+1-a.begin)%100==0:print(i+1,flush=True)
