"""Stateless lower-envelope frontier policy. Frozen objects contain only weights."""
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from maze.interface import Move

MOVES=tuple(Move)
OFFSETS=tuple(m.value for m in MOVES)
assert OFFSETS==((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
K=64
native=ctypes.CDLL(str(HERE/"frontier.dll")).frontier_features
fp=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
native.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*11+[fp,fp,np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS"),fp]
native.restype=None


def extract(view,use_paths=True):
    t=np.zeros((K,15),np.float32)
    a=np.zeros((8,K+7),np.float32)
    mask=np.zeros(8,np.uint8)
    current=np.zeros(K,np.float32)
    x,y=view.position
    native("".join(view.memory).encode("ascii"),len(view.memory[0]),len(view.memory),
           x,y,x+view.dx,y+view.dy,-1 if view.fuel_distance is None else view.fuel_distance,
           -1 if view.repair_distance is None else view.repair_distance,
           -1 if view.last_move is None else OFFSETS.index(view.last_move.value),
           int(view.moved is True),int(use_paths),t,a,mask,current)
    if not mask.any():mask[0]=1
    return t,a,mask.astype(bool),current


def features(view,proof=True):
    return extract(view,proof)[:3]


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.terminal=nn.Sequential(nn.Linear(13,16),nn.Tanh(),nn.Linear(16,1))
        self.physical=nn.Sequential(nn.Linear(7,12),nn.Tanh(),nn.Linear(12,1))
        for net in (self.terminal,self.physical):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def values(self,t):
        delta=6.*self.terminal(t[...,2:]).squeeze(-1).tanh()*(1.-t[...,2])
        return (t[...,1]+delta).masked_fill(t[...,0]==0,1e5)

    def scores(self,values,a,mask):
        h=(a[...,:K]+values.unsqueeze(-2)).amin(-1)
        loc=a[...,K:]
        tie=.55*loc[...,0]-.4*loc[...,1]+.06*loc[...,2]-.5*(loc[...,3]+loc[...,4])+.1*(loc[...,5]+loc[...,6])
        residual=.9*(tie+self.physical(loc).squeeze(-1)).tanh()
        # All descending-optimum neighbours are one whole unit below the current H.
        # Two bounded tie scores can differ by at most 1.8, less than the 3-unit margin.
        logits=-3*(h-h.amin(-1,keepdim=True))+residual
        return logits.masked_fill(~mask,-1e6),h

    def forward(self,t,a,mask):
        return self.scores(self.values(t),a,mask)[0]


class Frozen:
    __slots__=("net","proof")
    def __init__(self,net,proof=True):
        self.net=net.eval()
        self.proof=proof

    @torch.inference_mode()
    def choose_features(self,xs):
        return MOVES[int(self.net(*(torch.from_numpy(v) for v in xs)).argmax())]

    @torch.inference_mode()
    def inspect(self,view):
        t,a,mask,current=extract(view,self.proof)
        tv,av,mv=(torch.from_numpy(x) for x in (t,a,mask))
        values=self.net.values(tv)
        logits,h=self.net.scores(values,av,mv)
        act=int(logits.argmax())
        before=float((values+torch.from_numpy(current)).amin())
        return MOVES[act],before,float(h[act]),int(t[:,0].sum())

    def __call__(self,view):
        return self.choose_features(features(view,self.proof))


def load_policy(weights_path):
    net=Actor()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Frozen(net)
