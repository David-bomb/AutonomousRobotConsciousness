"""Ordinary-input viability estimates for complete sequences of legal moves and service contacts."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from global_atlas import HERE

DELAYS=(0,2,4,8,16,32)

@lru_cache(1)
def library():
    dll=ct.CDLL(str(HERE/"capacity_worlds.dll"))
    floats=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    dll.capacity_worlds.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,floats,ints]
    dll.capacity_full.argtypes=[ct.c_char_p]+[ct.c_int]*6+[floats]
    dll.read_paths.argtypes=[ct.c_char_p]
    assert dll.read_paths(os.fsencode(HERE/"paths.bin"))>0
    return dll

@lru_cache(1024)
def sample(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n=128):
    votes=np.zeros((6,9),np.float64);stats=np.zeros(7,np.int32)
    assert library().capacity_worlds(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n,291136201,votes,stats)==1
    assert (votes[:,1:]<=votes[:,:1]).all() and votes[0,0]<=2*stats[2]
    return votes,stats

def estimates(v,pair,n=128):
    w=len(v.memory[0]);x,y=v.position;p=y*w+x
    lx,ly=v.last_move.value if v.moved else (0,0)
    return sample("".join(v.memory).encode(),w,len(v.memory),p,p-lx-w*ly,p+v.dx+w*v.dy,
                  v.fuel_distance,v.repair_distance,*(-1 if d is None else d for d in pair),v.fuel,v.health,n)

def ratings(votes):
    # Worlds in which every alternative has failed provide no ranking information.
    rate=np.divide(votes[:,1:],votes[:,:1],out=np.zeros((6,8)),where=votes[:,:1]>0)
    weights=np.array([1.,.6,.4,.25,.12,.06])*(votes[:,0]/(votes[:,0]+3))
    return (rate[0],weights@rate/max(weights.sum(),1.e-8))
