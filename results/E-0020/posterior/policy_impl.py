"""Stateless policy for E20-P00..P03. Requires only the public BlindView fields."""
import ctypes
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SPATIAL = HERE.parent/"spatial"
spec = importlib.util.spec_from_file_location("e20_spatial_geometry",SPATIAL/"policy_impl.py")
spatial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spatial)
MOVES = spatial.MOVES
NATIVE = ctypes.CDLL(str(HERE/"worlds.dll"))
FIELDS = NATIVE.posterior_fields
array_type = np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
FIELDS.argtypes = [ctypes.c_char_p]+[ctypes.c_int]*8+[array_type]*3
FIELDS.restype = None


def features(view, geometry=True):
    t,base,mask = spatial.features(view,True)
    a = np.zeros((8,3,9),np.float32)
    a[:,:,:5] = base
    if not geometry:
        return t,a,mask
    mem = view.memory
    x,y = view.position
    votes = np.zeros((8,3),np.float32)
    excluded = np.zeros_like(votes)
    meta = np.zeros(2,np.float32)
    FIELDS("".join(mem).encode("ascii"),len(mem[0]),len(mem),x,y,x+view.dx,y+view.dy,
           -1 if view.fuel_distance is None else view.fuel_distance,
           -1 if view.repair_distance is None else view.repair_distance,votes,excluded,meta)
    maximum = votes[mask].max(0)
    a[:,:,5] = maximum-votes
    a[:,:,6] = excluded
    a[:,:,7] = meta[1]*maximum*(1.-t[:,6])
    # The unmodified S target stores log2(1 + estimated route length) / 6.
    if meta[1]>0:
        a[:,:,8] = np.clip(np.log2(meta[0]+1)-6*t[0,5],-2,2)*meta[1]
    return t,a,mask


class Actor(spatial.Actor):
    def __init__(self):
        super().__init__()
        self.mix = torch.nn.Parameter(torch.tensor([2.,2.8,2.8]))
        self.goal_scale = torch.nn.Parameter(torch.tensor(.6))

    def forward(self,t,a,mask):
        trust = self.mix.sigmoid()*a[...,7]
        gap = (1-trust)*a[...,0] + trust*2.7*a[...,5]
        excluded = torch.maximum(a[...,1],2.7*a[...,6])
        m = torch.cat((gap.unsqueeze(-1),excluded.unsqueeze(-1),a[...,2:5]),-1)
        delta = a[...,0,:,8]*self.goal_scale.clamp(0,1.5)
        adjusted = torch.stack((t[...,4]+delta*(t[...,1]+t[...,2]),
                                t[...,5]+delta*t[...,0]/6),-1)
        target = torch.cat((t[...,:4],adjusted,t[...,6:]),-1)
        return super().forward(target,m,mask)


class Frozen(spatial.Frozen):
    __slots__=()
    def __call__(self,view):
        return self.choose_features(features(view,self.proof))


def load_policy(weights_path):
    net=Actor()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Frozen(net)
