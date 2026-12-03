"""Exclude only actions that cannot complete in any branch of a range-consistent optimistic map."""
import ctypes as ct
from functools import lru_cache
import numpy as np

from policy import HERE,MOVES
from maze.grid import destination


@lru_cache(1)
def native():
    fn=ct.CDLL(str(HERE/"range_proof.dll")).range_proof
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*15+[np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")]
    fn.restype=None
    return fn


@lru_cache(8192)
def admissible(view,pair,wanted,depth):
    w=len(view.memory[0])
    x,y=view.position
    pos=x+y*w
    previous=-1
    if view.moved and all(k is not None for k in pair):
        dx,dy=view.last_move.value
        previous=pos-dx-w*dy
    result=np.zeros(3,np.int32)
    native()("".join(view.memory).encode("ascii"),w,len(view.memory),pos,previous,pos+view.dx+w*view.dy,
             view.fuel,view.health,view.fuel_distance,view.repair_distance,
             *[-1 if a is None else a for a in pair],80,depth,8,wanted,result)
    return tuple(map(int,result))


def veto(view,pair,action,depth=3):
    if min(view.fuel-view.fuel_distance,2*view.health-view.repair_distance)>8:
        return False
    from fuel_policy import coverage
    if min(coverage(view.memory))>=9:
        return False
    if sum(destination(view.window,(1,1),m) is not None for m in MOVES)<2:
        return False
    return not admissible(view,pair,1<<action,depth)[0]


def filter_scores(view,pair,q,depth=3):
    original=int(q.argmax())
    if not veto(view,pair,original,depth):
        return q
    legal=np.array([destination(view.window,(1,1),m) is not None for m in MOVES])
    all_moves=sum(1<<int(a) for a in np.flatnonzero(legal))
    mask=admissible(view,pair,all_moves,depth)[0]
    if not mask:
        return q
    return np.where([bool(mask&(1<<a)) for a in range(8)],q,-np.inf)
