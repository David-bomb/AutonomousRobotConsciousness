"""Select directions from feasible origin hypotheses at a compulsory first fuel stop."""
import numpy as np
from functools import lru_cache
from first_refuel import no_prior_fuel
from global_atlas import parent
from origin_samples import estimates


def options():
    thresholds=((1,.30,.40),(3,.18,.58),(8,.08,.72))
    return [(0,0,0.,0.)]+[(mode,*rule) for mode in range(1,5) for rule in thresholds]


@lru_cache(2048)
def base(v,pair):
    return parent().adjust(v,pair)


@lru_cache(2048)
def votes(v,pair):
    if not v.fuel_distance or v.fuel-v.fuel_distance not in (0,1) or not no_prior_fuel(v.memory,v.position,v.fuel):
        return None
    x,y=1,1
    if sum(v.window[y+j][x+i]!="#" for i,j in ((-1,0),(1,0),(0,-1),(0,1)))<2:return None
    ok,out,stats=estimates(v,pair)
    if not ok or not stats[1]:return None
    safe=out[:,:,1]+(out[:,:,2] if v.fuel-v.fuel_distance==1 else 0)
    return out[:,:,0]>0,safe,stats


def scores(v,pair,params):
    q=base(v,pair)
    mode,minimum,ceiling,advantage=params
    if not mode:return q,False
    data=votes(v,pair)
    if data is None:return q,False
    supported,safe,stats=data
    if mode==1:k=0
    elif stats[2]>=minimum:k=2 if mode==4 else 1
    elif mode==2:return q,False
    else:k=0
    if stats[1 if k==0 else 2]<minimum:return q,False
    own=int(q.argmax())
    if not supported[k,own] or safe[k,own]>ceiling:return q,False
    best=safe[k,supported[k]].max()
    if best-safe[k,own]<advantage:return q,False
    return np.where(supported[k] & np.isclose(safe[k],best,atol=1e-10,rtol=0),q,-1e12),False
