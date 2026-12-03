"""Measure complete wave9 continuation returns at early train forks, with already-moving controls."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,env_for,MOVES
from composed import late_scores
from goal_model import observed_input
from grouped_search import clone
from late_opportunities import advance,follow,parent
from maze.grid import destination
from opening_model import estimates

OUT=HERE/"early-physical-data"


def selected(row,baseline):
    env=env_for(row);pair=None,None
    seq=bytes.fromhex(baseline["base"]["actions"])
    cutoff=baseline["first_irreversible"];forks=[]
    for t,a in enumerate(seq[:80]):
        if cutoff is not None and t>cutoff:break
        v=env.view
        if env.refuels or env.repairs or late_scores(v,pair,1) is not None:break
        legal=[j for j,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
        if t>0 and len(legal)>1:
            slack=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
            forks.append((t,v.position,slack))
        pair=advance(env,a)
    if not forks:return []
    outcomes=[forks[-1]] if cutoff is not None else []
    outcomes.extend([forks[0],*sorted(forks,key=lambda f:abs(f[2]))])
    chosen=[]
    for item in outcomes:
        if all(k[1]!=item[1] for k in chosen):chosen.append(item)
        if len(chosen)==3:break
    return sorted(f[0] for f in chosen)


def collect(i,row):
    b=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert b["geometry"]==row["geometry"]
    seq=bytes.fromhex(b["base"]["actions"]);times=selected(row,b);env=env_for(row);pair=None,None
    states=[];images=[];perms=[];priors=[];aux=[];labels=[]
    for t in range(max(times,default=-1)+1):
        v=env.view
        if t in times:
            q=parent().adjust(v,pair);own=int(q.argmax());assert own==seq[t]
            raw,perm=observed_input(v,pair);images.append(raw[0]);perms.append(perm)
            priors.append(q);aux.append(estimates(v,pair));answers=np.full(8,-1,np.int8);runs={}
            for a,m in enumerate(MOVES):
                if destination(v.window,(1,1),m) is None:continue
                run=dict(actions=seq[t:].hex(),outcome=b["base"]["outcome"]) if a==own else follow(clone(env),pair,a)
                answers[a]=run["outcome"]=="SUCCESS";runs[a]=run
            labels.append(answers)
            states.append(dict(t=t,selected=own,runs=runs))
        pair=advance(env,seq[t])
    npz=OUT/f"{i:05}.npz";temp=npz.with_suffix(".partial.npz")
    np.savez_compressed(temp,image=images,perm=perms,prior=priors,aux=aux,labels=labels,geometry=row["geometry"])
    temp.replace(npz)
    return dict(geometry=row["geometry"],base=b["base"]["outcome"],forks=states)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=600
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);rows=SOURCE.read_bytes().splitlines()
    for i in range(a.begin,a.end):
        dst=OUT/f"{i:05}.json"
        if not dst.exists():
            r=collect(i,json.loads(rows[i]));tmp=dst.with_suffix(".partial")
            tmp.write_text(json.dumps(r,separators=(",",":")),encoding="utf8");tmp.replace(dst)
        if (i+1-a.begin)%25==0:print(i+1,flush=True)
