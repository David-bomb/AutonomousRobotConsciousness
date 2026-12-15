"""Frozen head with exact fuel reserve and inferred bridges of the visible maze lattice."""
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from departure_v2 import HERE,observed_pair

_ints=np.ctypeslib.ndpointer(np.int32);_floats=np.ctypeslib.ndpointer(np.float64)
known=ctypes.CDLL(str(HERE/'phase.dll')).survey
known.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*6),_floats,_ints];known.restype=None
infer=ctypes.CDLL(str(HERE/'lattice.dll')).complete_lattice
infer.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];infer.restype=None

@lru_cache(maxsize=32)
def inferred(memory,goal):
    w,h=len(memory[0]),len(memory);raw=bytearray(''.join(memory),'ascii');raw[goal]=ord('B')
    out=ctypes.create_string_buffer(w*h);infer(bytes(raw),w,h,0,out)
    return out.raw

def fields(v,use_prior):
    w=len(v.memory[0]);h=len(v.memory);pos=v.position[1]*w+v.position[0];goal=pos+w*v.dy+v.dx
    memory=inferred(v.memory,goal) if use_prior else ''.join(v.memory).encode('ascii')
    x=np.zeros((8,14));s=np.zeros(4,np.int32)
    known(memory,w,h,pos,goal,v.fuel,v.health,x,s)
    return x,tuple(map(int,s))

class Policy:
    def __init__(self,weights):
        self.w=np.asarray(weights['weights']);self.prior=weights['mode']
        if self.w.shape!=(3,14) or self.prior not in (0,1):raise ValueError('Invalid phase weights')
    def decide(self,v,previous=None):
        x,s=fields(v,False)
        if self.prior and not s[0]:
            xx,ss=fields(v,True)
            if ss[0] or not s[2]:x,s=xx,ss
        exact,renew,safe,mask=s
        if not (exact or renew or observed_pair(v.memory)) or not x.any():return None
        q=x@self.w[0 if exact else 1 if safe else 2]
        q[[not(mask&(1<<a)) for a in range(8)]]=-1.e9
        return q
    def active(self,v):return self.decide(v) is not None
    def scores(self,v,previous=None):
        q=self.decide(v,previous)
        if q is None:raise ValueError('Before departure handover')
        return q
def load(path=None):
    return Policy(json.loads(Path(path or HERE/'train-phase-weights.json').read_bytes()))
