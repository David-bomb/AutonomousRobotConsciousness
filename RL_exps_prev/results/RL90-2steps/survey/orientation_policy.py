"""Combine one frozen controller evaluated on the eight symmetries of the public view."""
from functools import lru_cache
import numpy as np
from composed import late_scores, correction
from global_atlas import parent
from maze.interface import Observation
from policy import MOVES


def vector(x,y,t):
    if t&1:x,y=y,x
    return -x if t&2 else x,-y if t&4 else y


permutations=tuple(tuple(next(j for j,m in enumerate(MOVES) if m.value==vector(*a.value,t)) for a in MOVES)
                   for t in range(8))


@lru_cache(512)
def grid(memory,t):
    if t&1:memory=tuple("".join(col) for col in zip(*memory))
    if t&2:memory=tuple(row[::-1] for row in memory)
    return tuple(reversed(memory)) if t&4 else memory


def turn(v,t):
    x,y=v.position
    w,h=len(v.memory[0]),len(v.memory)
    if t&1:x,y,w,h=y,x,h,w
    pos=(w-1-x if t&2 else x,h-1-y if t&4 else y)
    last=None if v.last_move is None else MOVES[permutations[t][MOVES.index(v.last_move)]]
    return Observation(grid(v.memory,t),grid(v.window,t),pos,*vector(v.dx,v.dy,t),
                       v.fuel_distance,v.repair_distance,v.fuel,v.health,last,v.moved)


@lru_cache(2048)
def predictions(v,pair):
    result=[]
    for t,mapping in enumerate(permutations):
        q=parent().adjust(turn(v,t),pair)[list(mapping)]
        result.append(q)
    values=np.stack(result)
    mask=values[0]>-1.e5
    assert np.all((values>-1.e5)==mask)
    # Equal scores share one vote, regardless of the array order in a rotated view.
    ties=(values==values.max(1)[:,None])&mask
    votes=(ties/ties.sum(1)[:,None]).sum(0)
    best=values[:,mask].max(1)[:,None]
    scale=np.maximum(.25,values[:,mask].std(1)[:,None])
    normalized=np.clip((values-best)/scale,-5,0)
    return votes,normalized,mask


def options():
    return [(0,0,0)]+[(limit,votes,mix) for limit in (3,9,99)
                       for votes,mix in ((6,0),(5,.4),(4,.7),(0,1.))]


def scores(v,pair,config):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair)
    limit,support,mix=config
    slack=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    if not limit or slack>limit or sum(q>-1.e5)<2:return q,False
    votes,normalized,mask=predictions(v,pair)
    if max(votes)<support:return q,False
    prior=normalized[0]
    average=normalized.mean(0)
    combined=(1.-mix)*votes/8+mix*average+.02*prior
    return np.where(mask,combined,-1.e6),False
