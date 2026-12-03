"""Stateless four-way prediction of resource necessity and one physical command."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, BlindView
from site_base import N_FEATURES, site_features


class NeedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.item=nn.Sequential(nn.Linear(N_FEATURES,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(6*48,48),nn.SiLU(),nn.Linear(48,4))

    def forward(self,x,kinds,valid):
        features=self.item(x)
        pools=[]
        for kind in (0,1,2):
            mask=((kinds==kind)&valid).unsqueeze(-1)
            center=(features*mask).sum(-2)/mask.sum(-2).clamp_min(1)
            peak=features.masked_fill(~mask,-1e4).amax(-2)
            pools.extend((center,torch.where(mask.any(-2),peak,0.)))
        return self.output(torch.cat(pools,-1))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet().requires_grad_(False)
        self.need=NeedNet()
        self.select=nn.Sequential(nn.Linear(10,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.select[-1].weight)
        nn.init.zeros_(self.select[-1].bias)
        self.register_buffer("threshold",torch.tensor(.65))

    def forward(self,ctx,prior,actions):
        correction=3*self.select(ctx).tanh()
        scores=prior+torch.cat((torch.zeros_like(correction),correction),-1)
        return torch.where(actions.unsqueeze(-1)==torch.arange(8,device=ctx.device),
                           scores.unsqueeze(-1),-10000.).amax(-2)


class Encoder:
    def __init__(self,net,mode="rank"):
        self.net=net
        self.mode=mode
        self.guard=GuardedPolicy(net.guard)
        self.options=lru_cache(maxsize=256)(self._options)
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _options(self,v):
        if type(v) is not BlindView:
            raise TypeError("expected BlindView")
        x,old,_,_=self.guard.inputs(v)
        control=int(self.net.guard(torch.from_numpy(x),torch.from_numpy(old)).argmax())
        raw,prior,_=self.guard.route.encode(v)
        scores=prior+self.net.guard.planner.adjust(torch.from_numpy(raw)).squeeze(-1).numpy()
        best=scores.argmax(axis=0)
        available=scores.max(axis=0)>-999
        both=int(np.argmax(scores.max(axis=0)[1:]))+1
        options=[int(best[k]) if available[k] else control for k in (0,1,2)]
        options.append(int(best[both]) if available[1:].all() else control)
        return control,options

    @torch.no_grad()
    def _encode(self,v):
        control,options=self.options(v)
        actions=np.array([control,control],np.int64)
        prior=np.array([0.,-10000.],np.float32)
        ctx=np.zeros(10,np.float32)
        if self.mode=="off":return ctx,prior,actions
        x,kinds,valid,*_=site_features(v)
        p=self.net.need(*(torch.from_numpy(a) for a in (x,kinds,valid))).softmax(-1).numpy()
        code=int(p.argmax());maximum=float(p[code])
        a=options[code]
        actions[1]=a
        threshold=float(self.net.threshold)
        prior[1]=np.clip(np.log(maximum/max(1e-7,1-maximum))-np.log(threshold/(1-threshold)),-5,5)
        ctx[:]=[*p,code in (1,3),code in (2,3),v.last_move is None,
                -1 if v.fuel_distance is None else min(3.,v.fuel_distance/25),
                -1 if v.repair_distance is None else min(3.,v.repair_distance/25),
                min(3.,max(abs(v.dx),abs(v.dy))/20)]
        return ctx,prior,actions


class Policy:
    def __init__(self,net):
        self.net=net
        self.encoder=Encoder(net)

    @torch.no_grad()
    def __call__(self,v):
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in self.encoder.encode(v))).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
