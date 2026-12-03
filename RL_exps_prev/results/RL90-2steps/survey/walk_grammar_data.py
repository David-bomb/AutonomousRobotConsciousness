"""Pair learned path probabilities with exactly the original tight-fuel observations."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE
from fuel_walk_data import selected_states
from fit_fuel_walk import fit_dataset
from walk_grammar import effects,augmented


def collect(begin,end):
    rows=SOURCE.read_bytes().splitlines();folder=HERE/"walk-grammar-data";folder.mkdir(exist_ok=True)
    for i in range(begin,end):
        name=f"{i:05}.npz";path=folder/name
        if path.is_file():continue
        row=json.loads(rows[i]);down=[];stats=[]
        for v,pair,target in selected_states(i,row):
            values=effects(v,pair)
            assert np.all(values[target]>0),(i,v.position,values,target)
            down.append(target);stats.append(values)
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,stats=stats,down=down,geometry=row["geometry"]);tmp.replace(path)
        if (i+1-begin)%100==0:print(i+1,flush=True)


def fit():
    groups=[[],[]]
    for i in range(2400):
        name=f"{i:05}.npz"
        with np.load(HERE/"fuel-walk-data"/name) as a,np.load(HERE/"walk-grammar-data"/name) as b:
            assert str(a["geometry"])==str(b["geometry"]) and np.array_equal(a["down"],b["down"])
            if len(a["own"]):
                # Column zero retains positive mass for every actual shortest movement.
                x=np.stack([augmented(s,f) for s,f in zip(b["stats"],a["features"])])
                groups[int(i%7==0)].append((x,a["mask"],a["down"],a["own"],a["slack"]))
    fit,val=[tuple(np.concatenate(col) for col in zip(*g)) for g in groups]
    fit_dataset(fit,val,HERE/"walk-grammar-rank.npz",HERE/"walk-grammar-fit.json")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("collect","fit"));p.add_argument("bounds",nargs="*",type=int)
    a=p.parse_args();torch.set_num_threads(1)
    if a.phase=="fit":fit()
    else:
        start,end=a.bounds;assert 0<=start<end<=2400;collect(start,end)
