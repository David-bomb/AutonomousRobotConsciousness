"""Deploy the terminal-reward actor or transfer its change relative to the frozen wave4 imitation."""
from functools import lru_cache

import numpy as np
import torch

from composed import actor,correction,early_score,late_scores
from goal_model import observed_input


@lru_cache(3)
def fixed(name):
    return actor(name)


@lru_cache(4096)
@torch.inference_mode()
def predictions(view,pair):
    x,perm=observed_input(view,pair)
    image=torch.from_numpy(x)
    return tuple(fixed(name)(image)[0][0].numpy()[perm] for name in ("clone-wave4","group-half","group-final"))


def options():
    return [(0,0.,0,False)] + [(head,coefficient,limit,direct) for head in (1,2)
                               for coefficient,limit,direct in ((.14,99,False),(.38,99,False),(.75,8,False),
                                                                (.34,8,True),(.68,99,True),(2.0,99,True))]


def scores(view,pair,parameters):
    tail=late_scores(view,pair,1)
    if tail is not None:
        return correction().adjust(view,pair,tail,True),True
    q=early_score(view,pair)
    mask=q>-1.e5
    head,coefficient,slack,direct=parameters
    if head and mask.sum()>1 and min(view.fuel-view.fuel_distance,2*view.health-1-view.repair_distance)<=slack:
        values=predictions(view,pair)
        delta=values[head] if direct else values[head]-values[0]
        delta=(delta-delta[mask].max()).clip(-8.,0.)
        q=np.where(mask,q+coefficient*delta,-1.e6)
    return correction().adjust(view,pair,q,False),False
