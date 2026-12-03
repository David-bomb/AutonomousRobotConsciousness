"""The runtime C ABI receives only the visible memory, current stocks and two preceding readings."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;SP=651;G=36;A=24;WIDTH=SP+G+8*A;REC=WIDTH+8
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
@lru_cache(1)
def lib():
    dll=ct.CDLL(str(HERE/'fuel_fields.dll'));dll.fuel_input.argtypes=[ct.c_char_p,*([ct.c_int]*3),integer,integer,integer,*([ct.c_int]*3),byte,integer];dll.fuel_input.restype=None
    dll.fuel_samples.argtypes=[ct.c_char_p,*([ct.c_int]*4),byte,*([ct.c_int]*3),ct.c_uint,ct.c_int,byte,integer];dll.fuel_samples.restype=ct.c_int;return dll
@lru_cache(1024)
def places(memory,goal):
    w=len(memory[0]);return np.array([y*w+x for c in 'FR' for y,s in enumerate(memory) for x,v in enumerate(s) if c==v]+[goal],np.int32)
@lru_cache(4096)
def inputs(v,h):
    w=len(v.memory[0]);p=v.position[0]+w*v.position[1];s=places(v.memory,p+v.dx+w*v.dy);now=np.array((v.fuel_distance,v.repair_distance),np.int32);old=np.array([-1 if i is None else i for i in h],np.int32);last=MOVES.index(v.last_move.value) if v.moved else 8
    out=np.empty(WIDTH,np.uint8);perm=np.empty(8,np.int32);lib().fuel_input(''.join(v.memory).encode(),w,len(v.memory),p,s,now,old,last,v.fuel,v.health,out,perm);return out,perm
