"""Resource-order constraints from every compatible assignment of the two nearest-distance gauges."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from policy import HERE,prior

native=ct.CDLL(str(HERE/"metric_guard.dll")).metric_options
integer=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
native.argtypes=[ct.c_char_p,*([ct.c_int]*4),integer,integer,integer,ct.c_int,ct.c_int,integer]
native.restype=None

@lru_cache(4096)
def counts(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    ux,uy=v.last_move.value if v.moved else (0,0)
    sites=prior.sites(v.memory,(x+v.dx,y+v.dy))
    order=np.r_[sites[1:],sites[0]].astype(np.int32)
    now=np.array([v.fuel_distance,v.repair_distance],np.int32)
    old=np.array([-1 if z is None else z for z in pair],np.int32)
    result=np.zeros((8,4),np.int32)
    native("".join(v.memory).encode("ascii"),w,len(v.memory),p,p-ux-w*uy,
           order,now,old,v.fuel,v.health,result)
    return result

def filter_scores(v,pair,q,mode):
    if mode=="none":return q
    if min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>18:return q
    choices=counts(v,pair)
    possible=choices[:,1]>0
    if not possible.any():return q
    filtered=np.where(possible,q,-1.e9)
    if mode=="proof":return filtered
    # Pressure-dependent learned adjustment combines the remaining assignments at 0/3/8 extra steps.
    softness=float(mode)
    fractions=choices[:,1:]/np.maximum(1,choices[:,0,None])
    robust=fractions@np.array([.55,.30,.15])
    return filtered+softness*robust
