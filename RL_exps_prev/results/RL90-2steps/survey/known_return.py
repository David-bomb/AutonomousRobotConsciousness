"""Prove failure of a parent continuation along a fully observed return to the last position."""
from functools import lru_cache
import numpy as np

from range_shield import admissible, veto
from policy import MOVES
from maze.grid import destination
from maze.interface import Observation


@lru_cache(1)
def parent():
    from fuel_policy import load
    return load()


def reverse(view,a):
    if not view.moved or view.last_move is None:
        return False
    dx,dy=view.last_move.value
    return MOVES[a].value==(-dx,-dy)


def successor(view,pair,action,phase):
    dx,dy=MOVES[action].value
    x,y=view.position[0]+dx,view.position[1]+dy
    f=view.fuel-1
    hp=view.health-phase
    tile=view.memory[y][x]
    if tile=="F":f=100
    if tile=="R":hp=100
    window=tuple("".join(view.memory[j][i] if 0<=j<len(view.memory) and 0<=i<len(view.memory[0]) else "#"
                         for i in range(x-1,x+2)) for j in range(y-1,y+2))
    assert all("?" not in row for row in window)
    return Observation(view.memory,window,(x,y),view.dx-dx,view.dy-dy,pair[0],pair[1],f,hp,MOVES[action],True)


def fatal_after_return(view,pair,action,phase,horizon):
    for _ in range(horizon):
        if not reverse(view,action) or any(v is None for v in pair):
            return False
        following=successor(view,pair,action,phase)
        if following.dx==following.dy==0:
            return False
        if min(following.health,following.fuel)<=0:
            return True
        pair=view.fuel_distance,view.repair_distance
        view=following
        phase=1-phase
        action=int(parent().scores(view,pair).argmax())
        # Here even a forced move can establish the impossibility of the prefix.
        if admissible(view,pair,1<<action,3)[0]==0:
            return True
    return False


@lru_cache(16384)
def fatal(view,pair,action):
    if veto(view,pair,action):
        return True
    from fuel_policy import coverage
    if (not reverse(view,action) or min(coverage(view.memory))>=9 or
            min(view.fuel-view.fuel_distance,2*view.health-view.repair_distance)>10):
        return False
    return all(fatal_after_return(view,pair,action,phase,9) for phase in (0,1))


def filter_scores(view,pair,q):
    original=int(q.argmax())
    if not fatal(view,pair,original):
        return q
    safe=[destination(view.window,(1,1),m) is not None and not fatal(view,pair,a) for a,m in enumerate(MOVES)]
    return np.where(safe,q,-np.inf) if any(safe) else q
