"""Predict whether to take an alternative public move and output eight frozen scores."""
from functools import lru_cache
import numpy as np
from combined_action import candidate
from composed import late_scores
from global_atlas import HERE,parent


@lru_cache(1)
def weights():
    with np.load(HERE/"combined-credit-weights.npz") as w:
        return w["parameters"].copy(),w["bias"].copy()


@lru_cache(1024)
def estimate(v,pair):
    proposal=candidate(v,pair)
    if proposal is None:return None
    action,own,x,_=proposal
    parameters,bias=weights()
    logits=[((x-center)/scale).clip(-5,5)@coef+b for (center,scale,coef),b in zip(parameters,bias)]
    terminal,fuel=1/(1+np.exp(-np.clip(logits,-32,32)))
    return action,own,(terminal,fuel,min(terminal,fuel))


def options():
    return [(0,0.)]+[(mode,cut) for mode in (1,2,3) for cut in (.35,.50,.65,.80)]


def scores(v,pair,config):
    base=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,cut=config
    if mode:
        change=estimate(v,pair)
        if change is not None:
            action,original,values=change
            assert original==int(base.argmax())
            if values[mode-1]>=cut:return np.equal(np.arange(8),action).astype(float),late
    return base,late
