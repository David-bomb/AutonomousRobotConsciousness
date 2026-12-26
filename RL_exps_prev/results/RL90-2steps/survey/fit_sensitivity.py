"""Collect shadow scores along real baseline prefixes and fit unchanged-stock terminal rewards."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE, SOURCE, env_for
from early_physical import selected
from fit_early_physical import logistic
from late_opportunities import advance
from resource_sensitivity import features, probes

OUT=HERE/"resource-sensitivity-data"


def collect(i,row):
    base=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert base["geometry"]==row["geometry"]
    seq=bytes.fromhex(base["base"]["actions"])
    times=selected(row,base)
    env=env_for(row);pair=(None,None)
    values=[];different=[]
    for t in range(max(times,default=-1)+1):
        if t in times:
            view=env.view
            raw=probes(view,pair)
            assert raw[0].argmax()==seq[t]
            values.append(features(raw,view.fuel,view.health,view.fuel_distance,view.repair_distance))
            different.append(np.any(raw.argmax(1)!=seq[t]))
        pair=advance(env,seq[t])
    dest=OUT/f"{i:05}.npz";tmp=dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp,x=values,changed=different,steps=times,geometry=row["geometry"])
    tmp.replace(dest)


def fit():
    groups=[[],[]]
    for i in range(600):
        with np.load(OUT/f"{i:05}.npz") as a, np.load(HERE/"early-physical-data"/f"{i:05}.npz") as b:
            assert str(a["geometry"])==str(b["geometry"]) and len(a["x"])==len(b["labels"])
            for x,y,prior,changed in zip(a["x"],b["labels"],b["prior"],a["changed"]):
                if changed:groups[int(i%7==0)].append((i,x,y,int(prior.argmax())))
    rows=[];w=[]
    for i,x,y,own in groups[0]:
        good,bad=np.flatnonzero(y==1),np.flatnonzero(y==0)
        for a in good:
            for b in bad:
                rows.append(x[a]-x[b]);w.append(1/(len(good)*len(bad)))
    assert rows,"No mixed training forks with stock-sensitive baseline scores"
    coef=logistic(np.array(rows),np.ones(len(rows)),np.array(w),2.)
    summary={}
    for name,states in zip(("fit","map_validation"),groups):
        rescued=lost=0
        for i,x,y,own in states:
            k=np.where(y>=0,x@coef,-1e9).argmax()
            rescued+=int(y[k]>y[own]);lost+=int(y[k]<y[own])
        summary[name]=dict(sensitive=len(states),maps=len({s[0] for s in states}),rescued=rescued,lost=lost)
    np.save(HERE/"sensitivity-rank.npy",coef)
    (HERE/"sensitivity-fit.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=("collect","fit"))
    parser.add_argument("bounds",nargs="*",type=int);args=parser.parse_args()
    torch.set_num_threads(1)
    if args.phase=="fit":fit()
    else:
        a,b=args.bounds;assert 0<=a<b<=600
        OUT.mkdir(exist_ok=True);rows=SOURCE.read_bytes().splitlines()
        for i in range(a,b):
            if not (OUT/f"{i:05}.npz").exists():collect(i,json.loads(rows[i]))
            if (i+1-a)%50==0:print(i+1,flush=True)
