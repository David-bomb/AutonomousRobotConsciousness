import ctypes as ct
from functools import lru_cache
import numpy as np
if __package__:
    from .common import HERE,SURVEY
else:
    from common import HERE,SURVEY

@lru_cache(2)
def binary(strict):
    if strict:
        fn=ct.CDLL(str(HERE/'joint.dll')).geodesics
        fn.argtypes=[ct.c_char_p]+[ct.c_int]*11+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
    else:
        fn=ct.CDLL(str(SURVEY/'fuel_walks.dll')).fuel_walks
        fn.argtypes=[ct.c_char_p]+[ct.c_int]*8+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
    fn.restype=ct.c_int;return fn
def params(v,pair):
    x,y=v.position;w=len(v.memory[0]);pos=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    return ''.join(v.memory).encode(),w,len(v.memory),pos,pos-dx-dy*w,x+v.dx+(y+v.dy)*w,v.fuel_distance,v.repair_distance if v.repair_distance is not None else -1,*(-1 if k is None else k for k in pair)
def walks(v,pair):
    return cached_walks(params(v,pair))
@lru_cache(4096)
def cached_walks(raw):
    out=np.zeros((8,4));assert binary(False)(*raw[:5],*raw[6:],out)==1;return out
def strict(v,pair,cap=350,quota=12):
    return cached_strict(params(v,pair),cap,quota)
@lru_cache(4096)
def cached_strict(raw,cap,quota):
    out=np.zeros((8,10));witness=np.empty((8,100),np.int32)
    assert binary(True)(*raw,cap,quota,out,witness)==1
    return out,tuple(tuple(int(k) for k in row if k>=0) for row in witness)

@lru_cache(1)
def joint_library():
    fn=ct.CDLL(str(HERE/'joint.dll')).geodesic_joint
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*11+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')]
    fn.restype=ct.c_int;return fn
def joint(v,pair,cap=1200,quota=2):return cached_joint(params(v,pair),cap,quota)
@lru_cache(2048)
def cached_joint(raw,cap,quota):
    out=np.zeros((8,10));paths=np.empty((8,100),np.int32);certs=np.empty((8,raw[2],raw[1]),np.uint8)
    assert joint_library()(*raw,cap,quota,out,paths,certs)==1
    return out,tuple(tuple(int(k) for k in row if k>=0) for row in paths),certs
