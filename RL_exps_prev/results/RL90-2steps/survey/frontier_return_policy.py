"""Physically calibrated stationary survey rule; each call returns exactly one eight-action score vector."""
from functools import lru_cache
import numpy as np
from composed import late_scores
from exit_frontier_policy import measure
from global_atlas import parent


@lru_cache(2048)
def actions(v,pair):
    return measure(v,pair)[0]


def options():
    return [(0,0)]+[(mode,gate) for mode in (1,2,3) for gate in (1,2,3,4)]


def scores(v,pair,config):
    mode,gate=config;q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    if not mode or not late:return q,late
    slack=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    if gate==2 and slack<6 or gate==3 and slack>12 or gate==4 and max(abs(v.dx),abs(v.dy))>14:return q,late
    own,strict,focused=actions(v,pair)
    move=(strict,focused,strict if strict==focused else own)[mode-1]
    return (q if move==own else np.equal(np.arange(8),move).astype(float)),late
