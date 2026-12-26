"""Remove a direction only when even the optimistic map requires returning from it before every landmark."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from composed import late_scores
from global_atlas import parent,HERE
from first_refuel import no_prior_fuel
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)


@lru_cache(1)
def library():
    d=ct.CDLL(str(HERE/"resource_pockets.dll"))
    d.resource_pockets.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    return d


@lru_cache(256)
def public_masks(memory,goal):
    w=len(memory[0]);h=len(memory);out=ct.create_string_buffer(w*h)
    assert library().resource_pockets("".join(memory).encode(),w,h,goal,out)==1
    return out.raw


def options():
    return [(0,0)]+[(mode,cut) for mode in (1,2,3,4) for cut in (1,3,8)]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,cut=params
    if not mode:return q,late
    f=v.fuel-v.fuel_distance
    slack=f if mode in (1,3) else min(f,2*v.health-v.repair_distance)
    if slack>cut:return q,late
    w=len(v.memory[0]);p=v.position[1]*w+v.position[0];goal=p+v.dx+w*v.dy
    mask=public_masks(v.memory,goal)[p]
    if not(mask&(1<<int(q.argmax()))):return q,late
    if mode==3 and not no_prior_fuel(v.memory,v.position,v.fuel):return q,late
    eligible=np.array([not(mask&(1<<j)) and destination(v.window,(1,1),m) is not None for j,m in enumerate(MOVES)])
    if not eligible.any() or mode==4 and eligible.sum()!=1:return q,late
    return np.where(eligible,q,-np.inf),late
