"""Forecast the chance of an exterior route from a known frontier to B within each budget."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from runtime import HERE
import torch
from torch import nn
lib=ct.CDLL(str(HERE/'gate.dll'))
ints=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');doubles=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
geometry_args=[ct.c_char_p,*([ct.c_int]*4)]
lib.gate_features.argtypes=[*geometry_args,doubles,ints];lib.gate_features.restype=ct.c_int
lib.gate_actions.argtypes=[*geometry_args,ct.c_int,ct.c_int,doubles,doubles,doubles];lib.gate_actions.restype=None
lib.training_distances.argtypes=[*geometry_args,ct.c_char_p,ints];lib.training_distances.restype=None
lib.training_window.argtypes=[ct.c_char_p,*([ct.c_int]*6),ct.c_void_p];lib.training_window.restype=ct.c_int

def features(args):
    n=args[1]*args[2];x=np.zeros((n,96));ids=np.empty(n,np.int32)
    k=lib.gate_features(*args,x,ids)
    return x[:k],ids[:k]

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(96,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,7))
    def forward(self,x):return self.net(x)
@lru_cache(1)
def model():
    net=Gate();net.load_state_dict(torch.load(HERE/'gate.pt',map_location='cpu',weights_only=True))
    net.eval().requires_grad_(False);return net
@lru_cache(64)
@torch.inference_mode()
def probabilities(blob):
    x=np.frombuffer(blob,dtype=np.float32).copy().reshape(-1,96)
    y=model()(torch.from_numpy(x)).softmax(-1).cumsum(-1)[:,:6].contiguous().numpy()
    return np.ascontiguousarray(y,dtype=np.float64)
def moves(v):
    w,h=len(v.memory[0]),len(v.memory);p=v.position[0]+w*v.position[1]
    args=(''.join(v.memory).encode(),w,h,p,p+v.dx+w*v.dy)
    x,ids=features(args);guide=np.zeros((8,12));confidence=np.zeros(12)
    if len(ids):
        prob=probabilities(x.astype(np.float32).tobytes())
        lib.gate_actions(*args,v.fuel,v.health,prob,guide,confidence)
    return guide,confidence
