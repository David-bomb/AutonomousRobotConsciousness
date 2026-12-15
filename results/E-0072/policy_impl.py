"""A shared neural scorer over distinct physical proposals in the current view."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from policy import BlindView,MOVES
import guard_base
import hindsight
import itinerary_base
import service_expert


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=guard_base.PhysicalNet().requires_grad_(False)
        self.itinerary=itinerary_base.Network().requires_grad_(False)
        self.service=service_expert.Network().requires_grad_(False)
        self.future=hindsight.Actor().requires_grad_(False)
        self.adjust=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.adjust[-1].weight);nn.init.zeros_(self.adjust[-1].bias)

    def forward(self,x):
        logits=.8*x[...,58]+self.adjust(x).squeeze(-1)
        return logits.masked_fill(x[...,62]<=0,-torch.inf)


class Policy:
    def __init__(self,m):
        self.m=m.eval()
        self.guard=guard_base.GuardedPolicy(m.guard)
        self.itinerary=itinerary_base.Policy(m.itinerary)
        self.service=service_expert.Policy(m.service)
        self.future=hindsight.Policy(m.future)
        self.features=lru_cache(maxsize=512)(self._features)

    @torch.no_grad()
    def _features(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        xx,base,_,_=self.guard.inputs(v)
        g=int(self.m.guard(torch.from_numpy(xx),torch.from_numpy(base)).argmax())
        proposals=[g]+[MOVES.index(fn(v)) for fn in (self.itinerary,self.service,self.future)]
        x=np.zeros((8,64),np.float32);x[:,:58]=xx
        x[proposals,np.arange(58,62)]=1
        x[:,62]=x[:,58:62].mean(-1)
        x[:,63]=len(set(proposals))>1
        return x

    @torch.no_grad()
    def distribution(self,v):
        x=self.features(v);ids=np.flatnonzero(x[:,62])
        if len(ids)==1:return x,ids,np.ones(1)
        device=next(self.m.adjust.parameters()).device
        logits=self.m(torch.as_tensor(x,device=device))[ids]/.8
        probs=logits.softmax(-1).cpu().numpy().astype(float)
        return x,ids,probs/probs.sum()

    def __call__(self,v):
        _,ids,p=self.distribution(v)
        return MOVES[int(ids[p.argmax()])]


def load_policy(weights_path):
    m=Model();m.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(m)
