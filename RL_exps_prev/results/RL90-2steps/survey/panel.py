"""Trainable combination of independent action scores at early service forks."""
from functools import lru_cache
import sys
import numpy as np
from policy import HERE,MOVES,archive_scores
from path_model import PathHead
from maze.grid import destination
sys.path.extend([str(HERE.parent/"returns"),str(HERE.parent/"sensor")])

@lru_cache(1)
def models():
    from structured import head
    from sensor_council import load
    return (PathHead(HERE/"path-head.pt"),head("spatialq2.json@0.6"),
            load(HERE.parent/"sensor/council_prefix/winner.pt"))

def scale(z,mask,temp):
    z=(np.array(z,float)-np.max(z[mask]))/temp
    return np.exp(np.clip(z,-15,0))

@lru_cache(8192)
def portfolio(v,pair):
    base=archive_scores(v,pair);original=int(base.argmax())
    path,returns,council=models()
    mask,_,viable,pref,grad=path.estimate(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float);stock=np.array([v.fuel,2*v.health-1])
    slack=stock-d
    priority=-slack/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    q=.8*(grad@mix)+.7*viable+.3*scale(pref,mask,1.);q[original]+=.52
    a=int(q.argmax())
    ret=returns(v,pair,original)
    rd=returns(v,pair,a)
    co=council.scores(v,pair)
    experts=[q,ret,rd,co]
    soft=[scale(z,mask,t) for z,t in zip(experts,(.35,.55,.55,.75))]
    return mask,np.array(soft),np.array([z.argmax() for z in experts]),min(slack[d>0],default=1000)

def options():
    result=[(1.,0.,0.,0.,0.,99.)]
    for support in (0.,.35,.8):
        for q,r,c in ((1.,.55,.42),(.72,.75,.55),(.60,.55,.85),(.90,.85,.25)):
            result.append((q,r,r*.65,c,support,99.))
    result.extend([(.75,.1,1.2,.3,.5,8.),(.8,.4,.65,1.3,.3,12.),
                   (.72,.8,.7,.85,1.2,6.),(.4,1.2,.25,.65,.6,18.)])
    return result

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    m,soft,choices,slack=portfolio(v,pair)
    weights=np.array(theta[:4]);votes=float(theta[4])
    if slack>theta[5]:weights[1:]*=.35
    q=weights@soft
    for j,action in enumerate(choices):q[action]+=votes*weights[j]
    return np.where(m,q,-1.e6)
