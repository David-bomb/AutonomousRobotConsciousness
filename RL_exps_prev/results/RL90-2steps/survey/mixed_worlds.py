"""Estimate successor feasibility from hypothetical ordinary-map completions of several forms."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from first_refuel import no_prior_fuel
from global_atlas import HERE


@lru_cache(1)
def library():
    dll=ct.CDLL(str(HERE/"mixed_worlds.dll"))
    doubles=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    dll.read_paths.argtypes=[ct.c_char_p]
    assert dll.read_paths(os.fsencode(HERE/"paths.bin"))>0
    dll.mixed_worlds.argtypes=[ct.c_char_p]+[ct.c_int]*13+[ct.c_uint,doubles,ints]
    dll.mixed_full.argtypes=[ct.c_char_p]+[ct.c_int]*6+[doubles]
    return dll


@lru_cache(1536)
def sample(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,health,first,n=128):
    out=np.zeros((4,8,6),np.float64);stats=np.zeros((2,6),np.int32)
    result=library().mixed_worlds(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,health,first,n,291135501,out,stats)
    assert result==1 and np.isfinite(out).all()
    return out,stats


def estimates(v,pair,n=128):
    w=len(v.memory[0]);x,y=v.position;p=y*w+x
    lx,ly=v.last_move.value if v.moved else (0,0)
    first=no_prior_fuel(v.memory,v.position,v.fuel)
    return sample("".join(v.memory).encode(),w,len(v.memory),p,p-lx-w*ly,p+v.dx+w*v.dy,
                  v.fuel_distance,v.repair_distance,*(-1 if d is None else d for d in pair),v.fuel,v.health,first,n)
