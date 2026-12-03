"""Use a learned confidence for a stateless estimate of an ordered corridor."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from policy import MOVES, BlindView
from route_base import Network as RouteNetwork, RouteEncoder


_native=ctypes.CDLL(str(Path(__file__).with_name("corridors.dll")))
_calc=_native.corridor_model
_calc.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*10+[
    np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")]
_calc.restype=None


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=RouteNetwork().requires_grad_(False)
        self.recognize=nn.Sequential(nn.Linear(12,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.recognize[-1].weight)
        nn.init.constant_(self.recognize[-1].bias,-5.)
        self.mix=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,3))
        self.strength=nn.Parameter(torch.tensor(1.5))

    def forward(self,gate,slopes,base,*,learn=False):
        confidence=self.recognize(gate).squeeze(-1)
        mixture=self.mix(gate).softmax(-1)
        score=(slopes*mixture.unsqueeze(-2)).sum(-1)
        valid=base > -1000
        old=(base-base.amax(-1,keepdim=True)).clamp(-5,0)
        conditional=(torch.nn.functional.softplus(self.strength)+.5)*score+.22*old
        # A low-confidence case reproduces the physically legal base ranking.
        prob=confidence.sigmoid()
        active=torch.where(prob>=.68,prob,torch.zeros_like(prob))
        combined=old+(conditional-old)*active.unsqueeze(-1)
        return combined.masked_fill(~valid,-1e4),confidence,conditional.masked_fill(~valid,-1e4)


class Encoder:
    def __init__(self,net,*,ignore_readings=False):
        self.net=net
        self.route=RouteEncoder()
        self.ignore_readings=ignore_readings
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        xx,pp,target_ids=self.route.encode(view)
        x,y=view.position
        w,h=len(view.memory[0]),len(view.memory)
        gx,gy=x+view.dx,y+view.dy
        sites=self.route.geometry(view.memory,gy*w+gx)[2]
        device=next(self.net.base.parameters()).device
        scores=(torch.as_tensor(pp,device=device)+self.net.base.adjust(torch.as_tensor(xx,device=device)).squeeze(-1)).cpu().numpy()
        a,k=np.unravel_index(scores.argmax(),scores.shape)
        target=sites[target_ids[a,k]]
        gate=np.zeros(12,np.float32)
        slopes=np.zeros((8,3),np.float32)
        f=-1 if self.ignore_readings or view.fuel_distance is None else view.fuel_distance
        r=-1 if self.ignore_readings or view.repair_distance is None else view.repair_distance
        _calc("".join(view.memory).encode("ascii"),w,h,x,y,gx,gy,int(target%w),int(target//w),f,r,gate,slopes)
        return gate,slopes,scores.max(axis=1)


class Policy:
    def __init__(self,net,*,ignore_readings=False):
        self.net=net
        self.encoder=Encoder(net,ignore_readings=ignore_readings)

    @torch.no_grad()
    def __call__(self,view):
        args=[torch.from_numpy(a) for a in self.encoder.encode(view)]
        return MOVES[int(self.net(*args)[0].argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(net.eval())
