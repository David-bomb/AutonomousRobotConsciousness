"""Stationary policy learned from physical trees. Inputs are the current view and two previous gauges."""
from functools import lru_cache
import numpy as np
from capacity_causal import candidate
from composed import late_scores
from global_atlas import parent,HERE


@lru_cache(1)
def weights():
    with np.load(HERE/"sequential-heads.npz") as z:return z["parameters"].copy(),z["bias"].copy()


@lru_cache(1024)
def predict(v,pair,own):
    proposal=candidate(v,pair,own)
    if proposal is None:return None
    a,_,x=proposal;params,bias=weights()
    value=[1/(1+np.exp(-np.clip(((x-center)/scale).clip(-5,5)@coef+b,-32,32))) for (center,scale,coef),b in zip(params,bias)]
    return a,(*value,min(value[0],value[2]))


def options():
    return [(0,0.)]+[(mode,cut) for mode in (1,2,3,4) for cut in (.5,.65,.8)]


def scores(v,pair,params):
    mode,cut=params;q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    if not mode:return q,late
    proposal=predict(v,pair,int(q.argmax()))
    if proposal is None or proposal[1][mode-1]<cut:return q,late
    return np.where(np.arange(8)==proposal[0],1.,0.),late
