"""Adjust the frozen wave 4 scores using action values from two measured continuations."""
from functools import lru_cache
import numpy as np
import torch
from composed import actor,early_score,late_scores,correction
from goal_model import observed_input


def options():
    return [(0.,99,False)]+[(w,slack,agree) for slack in (3,10,99)
        for w,agree in [(.09,False),(.24,False),(.44,True),(.8,True)]]


@lru_cache(4096)
@torch.inference_mode()
def posterior(v,pair):
    x,perm=observed_input(v,pair);image=torch.from_numpy(x)
    return tuple(actor(name)(image)[0][0].numpy()[perm] for name in ("paired-actor","branch-actor"))


def scores(v,pair,parameters):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=early_score(v,pair);w,limit,consensus=parameters
    mask=q>-1.e5
    if w and mask.sum()>1 and min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<=limit:
        new,prior=posterior(v,pair)
        a=int(np.where(mask,new,-1.e6).argmax());b=int(np.where(mask,prior,-1.e6).argmax())
        if a==b or not consensus:
            q=np.where(mask,q+w*(new-new[mask].max()),-1.e6)
    return correction().adjust(v,pair,q,False),False
