"""Collect ordinary features and actual post-action budget labels on unchanged real trips."""
import argparse
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip,goal_dist
from prepare_wave3 import SURVEY,ROOT
sys.path.insert(0,str(SURVEY))
from first_refuel import no_prior_fuel
from mixed_budget import active,features
from mixed_worlds import sample


def collect(index,row):
    rng=np.random.default_rng(29113561+index)
    b=Board(row);trip=Trip(b);w=b.width;g=goal_dist(b)
    source=SURVEY/"router-trips"/(row["name"]+".0.json")
    rec=json.loads(source.read_bytes());assert rec["geometry"]==row["geometry"]
    queue={};prev=trip.p;pf=pr=-1
    for t,a in enumerate(bytes.fromhex(rec["actions"])):
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot()
        if active(fuel,hp,fd,rd):
            legal=np.array([q!=trip.p for q in b.table[trip.p]])
            if legal.sum()>=2 and legal[a]:
                labels=np.zeros(8,bool)
                for j,q in enumerate(b.table[trip.p]):
                    if not legal[j]:continue
                    f=100 if b.tiles[q]=="F" else fuel-1;h=200 if b.tiles[q]=="R" else 2*hp-1
                    labels[j]=q!=b.goal and (f<=0 or min(g[q],b.lengths["F"][q])>f or min(g[q],b.lengths["R"][q])>h)
                key=(trip.p,prev,fd,rd,pf,pr,fuel,hp,t if t==0 else -1)
                if key not in queue:
                    queue[key]=(int(labels[legal].any() and not labels[legal].all()),rng.random(),bytes(trip.memory),
                                trip.p,prev,fd,rd,pf,pr,fuel,hp,a,labels,legal,t)
        prev=trip.p;pf,pr=fd,rd;trip.step(a)
    assert trip.status==rec["outcome"]
    candidates=list(queue.values())
    forced=max(candidates,key=lambda z:(z[0],z[1])) if candidates else None
    ordered=[] if forced is None else [forced]+sorted((a for a in candidates if a is not forced),key=lambda z:z[1])[:3]
    allx=[];ally=[];allm=[];owns=[];times=[]
    for _,_,raw,p,last,fd,rd,pf,pr,fuel,hp,a,truth,legal,t in ordered:
        mem=tuple(raw[j:j+w].decode() for j in range(0,len(raw),w));first=no_prior_fuel(mem,(p%w,p//w),fuel)
        out,stats=sample(raw,w,b.height,p,last,b.goal,fd,rd,pf,pr,fuel,hp,first)
        x,*_=features(out,stats,legal,first,fuel,hp,fd,rd,pf,pr,a)
        allx.append(x);ally.append(truth);allm.append(legal);owns.append(a);times.append(t)
    return dict(x=allx,y=ally,legal=allm,own=owns,step=times,geometry=row["geometry"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("start",type=int);p.add_argument("end",type=int);a=p.parse_args()
    assert 0<=a.start<a.end<=1600
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    folder=SURVEY/"mixed-budget-data";folder.mkdir(exist_ok=True)
    for i in range(a.start,a.end):
        dest=folder/f"{i:05}.npz"
        if not dest.exists():
            tmp=dest.with_suffix(".partial.npz");np.savez_compressed(tmp,**collect(i,json.loads(rows[i])));tmp.replace(dest)
        if (i+1-a.start)%100==0:print(i+1,flush=True)
