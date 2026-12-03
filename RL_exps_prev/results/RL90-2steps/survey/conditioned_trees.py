"""Search publicly compatible spanning-tree completions and inverse-map their action votes."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from walk_grammar import HERE, MAPPING, rotations, turn_position


@lru_cache(1)
def native():
    fn=ct.CDLL(str(HERE/"conditioned_trees.dll")).conditioned_trees
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*11+[ct.c_uint,
        np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS"),np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")]
    fn.restype=ct.c_int
    return fn


@lru_cache(2048)
def sample(flat,w,h,pos,prev,goal,fd,rd,pf,pr,fuel,draws=192):
    marked=bytearray(flat);marked[goal]=ord("B")
    grids=rotations(bytes(marked),w,h)
    keys=[(h if t&1 else w,w if t&1 else h,grids[t],turn_position(pos,w,h,t),
           turn_position(prev,w,h,t),turn_position(goal,w,h,t)) for t in range(8)]
    key=min(keys);width,height,grid,p,z,g=key
    out=np.zeros((2,8,5),np.float64);stats=np.zeros((2,4),np.int32)
    ok=native()(grid,width,height,p,z,g,fd,rd,pf,pr,fuel,draws,29113140,out,stats)
    assert ok>=0
    averaged=np.mean([out[:,MAPPING[t],:] for t,s in enumerate(keys) if s==key],axis=0)
    return bool(ok),averaged,stats


def estimates(v,pair,draws=192):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    return sample("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,p+v.dx+w*v.dy,
                  v.fuel_distance,v.repair_distance,*(-1 if x is None else x for x in pair),v.fuel,draws)
