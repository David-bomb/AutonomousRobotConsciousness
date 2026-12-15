"""Frozen direct action scorer for surveying and departing a renewable service pair."""
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
_floats=np.ctypeslib.ndpointer(np.float64)
_ints=np.ctypeslib.ndpointer(np.int32)
_arguments=[ctypes.c_char_p,*([ctypes.c_int]*6),_floats,_ints]

def function(path,name):
    f=getattr(ctypes.CDLL(str(path)),name)
    f.argtypes=_arguments;f.restype=None
    return f

@lru_cache(maxsize=256)
def observed_pair(memory):
    kinds=set()
    for y,row in enumerate(memory):
        for x,c in enumerate(row):
            if c in "FR" and all("?" not in line[x-1:x+2] for line in memory[y-1:y+2]):
                kinds.add(c)
    return len(kinds)==2

class Policy:
    def __init__(self,weights):
        self.weights=np.asarray(weights["weights"],dtype=np.float64)
        mode=weights["mode"]
        if isinstance(mode,list):
            index,trigger,_=mode
            if trigger or not 0<=index<20:raise ValueError("Unsupported departure weights")
            self.risk=np.eye(20)[index];exact_fuel=False
        else:
            if mode.get("trigger",0):raise ValueError("Unsupported departure weights")
            self.risk=np.asarray(mode["coefficients"],dtype=np.float64);exact_fuel=mode["exact_fuel"]
        if self.weights.shape!=(3,14) or self.risk.shape!=(20,):raise ValueError("Invalid score dimensions")
        self.known=function(HERE/("phase.dll" if exact_fuel else "survey-v2.dll"),"survey")
        self.portals=function(HERE/"portal.dll","portals")

    def decide(self,v,previous=None):
        w=len(v.memory[0]);h=len(v.memory);pos=w*v.position[1]+v.position[0]
        args=("".join(v.memory).encode("ascii"),w,h,pos,pos+v.dy*w+v.dx,v.fuel,v.health)
        x=np.zeros((8,14));s=np.zeros(4,np.int32)
        self.known(*args,x,s)
        exact,renew,safe,mask=map(int,s)
        if not(exact or renew or observed_pair(v.memory)) or not x.any():return None
        group=0 if exact else 1 if safe else 2
        q=x@self.weights[group]
        if group==2:
            out=np.zeros((8,20));bounds=np.zeros(4,np.int32)
            self.portals(*args,out,bounds)
            q=q/20.+3.*out@self.risk
        q[[not(mask&(1<<a)) for a in range(8)]]=-1.e9
        return q

    def active(self,v):return self.decide(v) is not None

    def scores(self,v,previous=None):
        q=self.decide(v,previous)
        if q is None:raise ValueError("Before departure handover")
        return q

def load(path=None):
    return Policy(json.loads(Path(path or HERE/"train-portal-weights.json").read_bytes()))
