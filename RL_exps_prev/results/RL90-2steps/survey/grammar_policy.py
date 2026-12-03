"""Estimate a service direction by summing learned local path transitions over the measured length."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
import numpy as np
from composed import correction,early_score,late_scores
from policy import HERE,MOVES,prior
from path_model import integer
from fit_spatial import SOURCE
from runtime import frozen_posteriors,env_for,Status

FAMILIES=("corridors","branching","loops","rooms")


@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"grammar.dll"))
    lib.grammar_sample.argtypes=[ct.c_char_p,*([ct.c_int]*4),ct.c_uint32]
    lib.grammar_io.argtypes=[ct.c_char_p,ct.c_int];lib.grammar_io.restype=ct.c_int
    lib.grammar_forecast.argtypes=[ct.c_char_p,*([ct.c_int]*4),integer,integer,integer,np.ctypeslib.ndpointer(np.float64)]
    lib.grammar_forecast.restype=None
    return lib


def fit():
    raw=SOURCE.read_bytes().splitlines()[:4000]
    for i,line in enumerate(raw):
        r=json.loads(line);g=r["grid"]
        native().grammar_sample("".join(g).encode(),len(g[0]),len(g),FAMILIES.index(r["family"]),48,
                                int(r["geometry"][:8],16)^625711)
        if (i+1)%500==0:print(i+1,flush=True)
    path=HERE/"grammar.bin";assert native().grammar_io(os.fsencode(path),1)
    (HERE/"grammar-fit.json").write_text(json.dumps(dict(geometries=len(raw),sampled_destinations=48,
        source_range=[0,4000],family_names=FAMILIES,sha256=sha256(path.read_bytes()).hexdigest()),indent=2))


@lru_cache(1)
def trained():
    lib=native()
    if not lib.grammar_io(os.fsencode(HERE/"grammar.bin"),0):raise ValueError("Missing transition counts")
    return lib


@lru_cache(2048)
def predict(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=x+w*y;dx,dy=v.last_move.value if v.moved else (0,0)
    ids=prior.sites(v.memory,(x+v.dx,y+v.dy))[1:].copy()
    now=np.array([v.fuel_distance,v.repair_distance],np.int32)
    old=np.array([-1 if d is None else d for d in pair],np.int32)
    out=np.zeros((8,4));trained().grammar_forecast("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,ids,now,old,out)
    return out[:,:2]/np.maximum(out[:,:2].sum(0),1.e-100),out.sum(0)[:2]


def options():
    return [(0.,0,0.,False)]+[(gain,slack,margin,fuel_only) for slack in (2,7,16) for gain,margin,fuel_only in
        [(.35,0.,False),(.85,.12,False),(1.65,.32,False),(.95,.15,True)]]


def scores(v,pair,params):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=early_score(v,pair);gain,cut,margin,fuel_only=params;legal=q>-1.e5
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    slack=stock-d
    if gain and legal.sum()>1 and slack.min()<=cut and max(v.fuel,v.health)<95:
        p,count=predict(v,pair);priority=-slack/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3)
        priority[d==0]=-100;mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
        if fuel_only:mix=np.array([1.,0.]) if slack[0]<=cut else np.zeros(2)
        ordered=np.sort(p,axis=0);mix*=((ordered[-1]-ordered[-2])>=margin)&(count>0)
        q=np.where(legal,q+gain*(p@mix),-1.e6)
    return correction().adjust(v,pair,q,False),False


def check():
    from collections import Counter
    metrics=Counter()
    for raw in SOURCE.read_bytes().splitlines()[8200:8350]:
        row=json.loads(raw);env=env_for(row);pair=(None,None);steps=0
        while env.status==Status.RUNNING and steps<25:
            v=env.view;tail=late_scores(v,pair,1)
            if tail is not None:break
            q=early_score(v,pair);mask,_,_,_,learned=frozen_posteriors(v,pair)
            if mask.sum()>=2:
                pred,counts=predict(v,pair)
                for k,mark in enumerate("FR"):
                    if not counts[k]:continue
                    measured=(v.fuel_distance,v.repair_distance)[k]
                    terms=dict(posterior=int(np.where(mask,pred[:,k],-1).argmax()),
                               baseline=int(np.where(mask,learned[:,k],-1).argmax()))
                    true=env._lengths[mark]
                    for name,a in terms.items():
                        dx,dy=MOVES[a].value;x,y=v.position
                        metrics[name+"_"+mark]+=int(true[(x+dx,y+dy)]<measured)
                    metrics["n_"+mark]+=1
            a=int(correction().adjust(v,pair,q,False).argmax());pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a]);steps+=1
    (HERE/"grammar-probe.json").write_text(json.dumps(dict(geometries=150,counts=dict(metrics)),indent=2));print(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["fit","check"]);args=p.parse_args()
    if args.action=="fit":fit()
    else:check()
