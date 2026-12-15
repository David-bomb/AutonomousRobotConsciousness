"""Physical G05 actions with a ranker over paths compatible with the current readings."""
import ctypes
from pathlib import Path
import numpy as np
import torch
from torch import nn
from guard_base import GuardedPolicy
from direction_base import PhysicalNet
from policy import BlindView, MOVES


_DLL = ctypes.CDLL(str(Path(__file__).with_name("path_kernel.dll")))
_kernel = _DLL.path_scores
_kernel.argtypes = [ctypes.c_char_p, *([ctypes.c_int]*7), ctypes.c_void_p, ctypes.c_void_p]
_kernel.restype = ctypes.c_int


def path_features(view, selected):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    x,y=view.position
    h,w=len(view.memory),len(view.memory[0])
    p=y*w+x
    target=(y+view.dy)*w+x+view.dx
    d=[-1 if r is None else r for r in (view.fuel_distance,view.repair_distance)]
    features=np.zeros((2,8,14),np.float32)
    meta=np.zeros(16,np.int32)
    rc=_kernel("".join(view.memory).encode("ascii"),h,w,p,target,*d,int(selected),
               features.ctypes.data,meta.ctypes.data)
    if rc!=0:
        raise ValueError("Invalid public grid dimensions")
    return features,meta


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.legacy=PhysicalNet()
        self.rank=nn.Sequential(nn.Linear(14,48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)
        self.register_buffer("gain",torch.tensor(0.))

    def ranking(self,feat,ablate=False):
        if ablate:
            feat=torch.cat([feat[...,:8],torch.zeros_like(feat[...,8:])],dim=-1)
        prior=-4.*feat[...,4]
        score=prior+2.*torch.tanh(self.rank(feat).squeeze(-1)/2.)
        return score.masked_fill(feat[...,0]<.5,-10000.)

    def forward(self,geom,base,feat,kind,ablate=False):
        legacy=self.legacy(geom,base)
        ranks=self.ranking(feat,ablate)
        # kind is -1 for B, missing evidence, zero distance or incompatible target.
        pair=ranks.reshape(-1,2,8)
        k=kind.reshape(-1)
        r=pair[torch.arange(len(k),device=k.device),k.clamp_min(0)].reshape_as(base)
        legal=base>-999
        center=(r.masked_fill(~legal,0.)).sum(-1,keepdim=True)/legal.sum(-1,keepdim=True).clamp_min(1)
        bias=(r-center).clamp(-2.,2.)*(kind>=0).unsqueeze(-1)*legal
        return legacy+self.gain*bias


class Policy:
    def __init__(self,net):
        self.net=net
        self.guard=GuardedPolicy(net.legacy)

    def inputs(self,view):
        geom,base,_,target=self.guard.inputs(view)
        features,meta=path_features(view,target)
        w=len(view.memory[0])
        char=view.memory[target//w][target%w]
        kind={"F":0,"R":1}.get(char,-1)
        if kind>=0:
            reading=(view.fuel_distance,view.repair_distance)[kind]
            lo,hi=meta[11:13]
            if reading is None or reading<=0 or lo<0 or lo>reading or (hi>=0 and hi<reading):
                kind=-1
        return (geom,base,features,np.int64(kind)),meta

    @torch.inference_mode()
    def __call__(self,view):
        z,_=self.inputs(view)
        logits=self.net(*(torch.as_tensor(a) for a in z))
        return MOVES[int(logits.argmax())]


def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
