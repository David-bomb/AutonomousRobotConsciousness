"""Frozen, stateless two-period departure scorer selected by train returns."""
import ctypes
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
_native=ctypes.CDLL(str(HERE/"survey-v2.dll")).survey
_native.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*6),
                  np.ctypeslib.ndpointer(np.float64),np.ctypeslib.ndpointer(np.int32)]
_native.restype=None


@lru_cache(maxsize=256)
def observed_pair(memory):
    kinds=set()
    for y,line in enumerate(memory):
        for x,c in enumerate(line):
            if c in "FR" and all("?" not in row[x-1:x+2] for row in memory[y-1:y+2]):
                kinds.add(c)
    return len(kinds)==2


class Policy:
    def __init__(self, weights):
        self.weights=np.asarray(weights,dtype=np.float64)
        if self.weights.shape!=(3,14):raise ValueError("Invalid frozen weights")

    def decide(self, v, previous=None):
        x,y=v.position
        w=len(v.memory[0]);h=len(v.memory);pos=y*w+x
        fields=np.zeros((8,14));state=np.zeros(4,np.int32)
        _native("".join(v.memory).encode("ascii"),w,h,pos,pos+w*v.dy+v.dx,v.fuel,v.health,fields,state)
        exact,renewable,survey,mask=map(int,state)
        if not (exact or renewable or observed_pair(v.memory)) or not fields.any():
            return None
        group=0 if exact else 1 if survey else 2
        scores=fields@self.weights[group]
        scores[[not(mask & (1<<a)) for a in range(8)]]=-1.e9
        return scores

    def active(self, v):
        return self.decide(v) is not None

    def scores(self, v, previous=None):
        scores=self.decide(v,previous)
        if scores is None:raise ValueError("Before departure handover")
        return scores


def load(path=None):
    return Policy(json.loads(Path(path or HERE/"train-reserve-weights.json").read_bytes())["weights"])
