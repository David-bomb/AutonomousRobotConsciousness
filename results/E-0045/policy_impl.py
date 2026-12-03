"""Stateless physical controller. Geometry and route selection see only BlindView."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, BlindView
from segments import Probabilities, route


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet()
        self.geometry=Probabilities()
        self.gate=nn.Parameter(torch.tensor([-.35,1.,0.,0.,0.]))


class Actor:
    def __init__(self,net,mode):
        self.net=net
        self.mode=mode
        self.guard=GuardedPolicy(net.guard)
        self.inputs=lru_cache(maxsize=64)(self._inputs)

    @torch.inference_mode()
    def _inputs(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x,prior,_,target=self.guard.inputs(view)
        base=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(prior)).argmax())
        if self.mode=="base":
            return base,base,np.zeros(5,np.float32)
        proposal,features=route(view,target,base,self.net.geometry,self.mode)
        return base,proposal,features

    def __call__(self,view):
        base,proposal,features=self.inputs(view)
        logit=float(np.dot(self.net.gate.detach().numpy(),features))
        return MOVES[proposal if logit>0 else base]


def load_policy(weights_path):
    payload=torch.load(weights_path,map_location="cpu",weights_only=True)
    net=Network()
    net.load_state_dict(payload["state"])
    return Actor(net.eval(),payload["mode"])
