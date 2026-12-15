"""Fit physical actions to Monte Carlo return differences; current BlindView only."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from policy import MOVES, BlindView
from route_base import Network as RouteNetwork, RouteEncoder
from service_base import encode as service_features


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=RouteNetwork().requires_grad_(False)
        self.embed=nn.Sequential(nn.Linear(106,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh())
        self.value=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self,route,prior,service,other):
        first=self.base(route,prior)
        mask=(other>-1000)
        safe=torch.cat([route.flatten(-2),prior.clamp(-20.,8.)/8.,service.clamp(-8,8),
                        first.clamp(-20.,8.).unsqueeze(-1)/8.,other.clamp(-20.,8.).unsqueeze(-1)/8.,
                        mask.float().unsqueeze(-1)],-1)
        z=self.embed(safe)
        ctx=z.masked_fill(~mask.unsqueeze(-1),-10.).amax(-2,keepdim=True).expand_as(z)
        values=self.value(torch.cat([z,ctx],-1)).squeeze(-1)
        return (first+10*values).masked_fill(~mask,-1e4),values


class Encoder:
    def __init__(self):
        self.route=RouteEncoder()
        self.encode=lru_cache(maxsize=256)(self._encode)

    def _encode(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        route,prior=self.route.encode(view)
        service,other=service_features(view)
        return route,prior,service,other


class Policy:
    def __init__(self,net):
        self.net=net
        self.encoder=Encoder()

    @torch.no_grad()
    def __call__(self,view):
        data=[torch.from_numpy(a) for a in self.encoder.encode(view)]
        return MOVES[int(self.net(*data)[0].argmax())]


def load_policy(weights_path):
    model=Network()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model.eval())
