"""Deployment ABI. The only native call accepts the ordinary robot observation."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
@lru_cache(1)
def encoder():
    arr=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');ci=ct.c_int;dll=ct.CDLL(str(HERE/'reserve.dll'));f=dll.delay_input;f.argtypes=[ct.c_char_p,ci,ci,ci,arr,arr,arr,ci,ci,ci,byte,arr];f.restype=None;return f
@lru_cache(1024)
def places(memory,goal):
    w=len(memory[0]);return np.array([y*w+x for c in 'FR' for y,row in enumerate(memory) for x,value in enumerate(row) if value==c]+[goal],np.int32)
@lru_cache(1024)
def inputs(v,h):
    w=len(v.memory[0]);pos=v.position[0]+w*v.position[1];sites=places(v.memory,pos+v.dx+w*v.dy);now=np.array((v.fuel_distance,v.repair_distance),np.int32);prev=np.array([-1 if q is None else q for q in h],np.int32);last=MOVES.index(v.last_move.value) if v.moved else 8
    x=np.empty(1923,np.uint8);perm=np.empty(8,np.int32);encoder()(''.join(v.memory).encode(),w,len(v.memory),pos,sites,now,prev,last,v.fuel,v.health,x,perm);return x,perm
