"""Select one physical action from current telemetry and the two previous measured service distances."""
from functools import lru_cache
import numpy as np
from capacity_causal import candidate
from composed import late_scores
from global_atlas import parent,HERE


@lru_cache(1)
def weights():
    with np.load(HERE/"credit-return-weights.npz") as w:
        return w["parameters"].copy(),w["bias"].copy()


@lru_cache(1024)
def estimate(v,pair,own):
    proposal=candidate(v,pair,own)
    if proposal is None:return None
    action,_,x=proposal;params,bias=weights()
    logits=[((x-mean)/scale).clip(-5,5)@coefs+b for (mean,scale,coefs),b in zip(params,bias)]
    return action,1/(1+np.exp(-np.clip(logits,-32,32)))


def options():
    return [(0,0.)]+[(mode,cut) for mode in (1,2,3) for cut in (.35,.5,.65,.8)]


def scores(v,pair,config):
    mode,cut=config;q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    if mode:
        result=estimate(v,pair,int(q.argmax()))
        if result is not None and result[1][mode-1]>=cut:
            return np.equal(np.arange(8),result[0]).astype(float),late
    return q,late
