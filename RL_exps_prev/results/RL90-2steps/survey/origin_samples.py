"""Pool next-gauge votes on hypothetical trees with feasible origins and initial resources."""
import ctypes as ct
from functools import lru_cache

import numpy as np
from walk_grammar import HERE, MAPPING, rotations, turn_position


@lru_cache(1)
def native():
    fn=ct.CDLL(str(HERE/"origin_samples.dll")).origin_samples
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,
        np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS"),np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")]
    fn.restype=ct.c_int
    return fn


@lru_cache(2048)
def sample(flat,w,h,pos,prev,goal,fd,rd,pf,pr,fuel,health,draws=192):
    grids=rotations(flat,w,h)
    keys=[(h if t&1 else w,w if t&1 else h,grids[t],turn_position(pos,w,h,t),
           turn_position(prev,w,h,t),turn_position(goal,w,h,t)) for t in range(8)]
    width,height,grid,p,z,g=min(keys)
    out=np.zeros((3,8,3),np.float64)
    stats=np.zeros(4,np.int32)
    ok=native()(grid,width,height,p,z,g,fd,rd,pf,pr,fuel,health,draws,291135401,out,stats)
    assert ok>=0
    tied=[out[:,MAPPING[t],:] for t,k in enumerate(keys) if k==(width,height,grid,p,z,g)]
    return bool(ok),np.mean(tied,axis=0),stats


def estimates(v,pair):
    w=len(v.memory[0]);x,y=v.position;p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    return sample("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,p+v.dx+w*v.dy,
                  v.fuel_distance,v.repair_distance,*(-1 if z is None else z for z in pair),v.fuel,v.health)
