"""Native message dispatch and action-aligned features for both kinds of service."""
import ctypes as C
from functools import lru_cache
import numpy as np
try:
    from .common import HERE,MOVES
except ImportError:
    from common import HERE,MOVES

def pointer(a):
    return C.c_void_p(a.ctypes.data)

@lru_cache(1)
def kernel():
    p=next(f for f in (HERE/"messages.dll",HERE/"libmessages.so",HERE/"libmessages.dylib") if f.exists())
    lib=C.CDLL(str(p));fn=lib.gauge_message
    fn.argtypes=[C.c_char_p]+[C.c_int]*6+[C.c_void_p]*4
    fn.restype=C.c_int
    return fn

def args(v,old):
    previous=np.array([-1 if i is None else i for i in old],dtype=np.int32)
    sensor=np.array([-1 if i is None else i for i in (v.fuel_distance,v.repair_distance)],dtype=np.int32)
    return ("".join(v.memory).encode("ascii"),len(v.memory[0]),len(v.memory),*v.position,
            -1 if v.last_move is None else MOVES.index(v.last_move),int(bool(v.moved)),sensor,previous)

def masses(params,theta):
    board,w,h,x,y,a,moved,sensor,previous=params
    theta=np.ascontiguousarray(theta,dtype=np.float64);result=np.empty((2,8),np.float64)
    rc=kernel()(board,w,h,x,y,a,moved,pointer(sensor),pointer(previous),pointer(theta),pointer(result))
    if rc:raise ValueError(f"Invalid graph input {rc}")
    return result

def signals(raw):
    peak=raw.max(axis=1,keepdims=True)
    frac=raw/np.maximum(peak,1e-90)
    share=raw/np.maximum(raw.sum(axis=1,keepdims=True),1e-90)
    return np.stack((raw>0,frac,np.maximum(-16,np.log(np.maximum(frac,1e-30)))/8,
                     share,np.broadcast_to((raw>0).sum(axis=1,keepdims=True)/8,raw.shape)),axis=-1).astype(np.float32)
