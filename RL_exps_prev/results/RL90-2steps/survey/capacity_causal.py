"""Estimate the consequences of taking an alternate move recommended by a hypothetical service chain."""
from functools import lru_cache
import numpy as np
from capacity_worlds import estimates,ratings
from first_refuel import no_prior_fuel
from global_atlas import parent
from global_atlas import HERE
from composed import late_scores
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)

def candidate(v,pair,own):
    if min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>12:return None
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()<2 or not legal[own]:return None
    votes,stats=estimates(v,pair)
    if votes[0,0]<2:return None
    plain,delay=ratings(votes)
    score=np.maximum(plain-plain[own],delay-delay[own])
    best=score[legal].max()
    if best<.12:return None
    tie=legal & (score>=best-.025)
    q=parent().adjust(v,pair)
    a=int(np.where(tie,q,-np.inf).argmax())
    dF,dR=v.fuel_distance,v.repair_distance
    pf,pr=(0 if old is None else old-new for old,new in zip(pair,(dF,dR)))
    rev=tuple(-t for t in v.last_move.value) if v.moved else (0,0)
    rates=np.divide(votes[:,1:],votes[:,:1],out=np.zeros((6,8)),where=votes[:,:1]>0)
    features=[*rates[:,own],*rates[:,a],*np.log1p(votes[:,0])/4,*np.log1p(stats[1:])/4,
              v.fuel/70,v.health/70,dF/35,dR/35,np.clip(v.fuel-dF,-20,40)/10,np.clip(2*v.health-dR,-20,40)/10,
              float(no_prior_fuel(v.memory,v.position,v.fuel)),pf,pr,legal.sum()/5,own>=4,a>=4,
              MOVES[own].value==rev,MOVES[a].value==rev,np.clip(q[own]-q[a],0,10)/5,
              plain[a]-plain[own],delay[a]-delay[own]]
    return a,float(best),np.asarray(features,np.float32)

@lru_cache(1)
def weights():
    with np.load(HERE/"capacity-causal-weights.npz") as z:
        return z["parameters"].copy(),z["bias"].copy()

@lru_cache(1024)
def predictions(v,pair,own):
    proposal=candidate(v,pair,own)
    if proposal is None:return None
    a,_,x=proposal
    params,bias=weights()
    scores=[]
    for (center,scale,coef),offset in zip(params,bias):
        y=((x-center)/scale).clip(-5,5)@coef+offset
        scores.append(1/(1+np.exp(-np.clip(y,-32,32))))
    return a,*scores

def options():
    return [(0,0.)]+[(mode,t) for mode in (1,2,3,4) for t in (.50,.65,.80)]

def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,threshold=params
    if not mode:return q,late
    if mode==4 and not no_prior_fuel(v.memory,v.position,v.fuel):return q,late
    proposal=predictions(v,pair,int(q.argmax()))
    if proposal is None:return q,late
    a,term,physical=proposal
    value={1:term,2:physical,3:min(term,physical),4:term}[mode]
    if value<threshold:return q,late
    return np.where(np.arange(8)==a,1.,0.),late
