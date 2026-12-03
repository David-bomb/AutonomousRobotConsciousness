"""BlindView-only conditional geometry and trainable physical-action mixer."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE),str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES, OFFSETS, BlindView, edges
from structures import worlds

_source = ROOT/"results/E-0020/itinerary/policy_impl.py"
_spec = importlib.util.spec_from_file_location("e0020_itinerary_for_h",_source)
itinerary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(itinerary)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = itinerary.Network()
        self.mix = nn.Sequential(nn.Linear(14,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self,base,x,rule):
        return base + rule + x[...,9] * self.mix(x).squeeze(-1)


class Policy:
    def __init__(self,net,mode="full"):
        self.net = net
        self.mode = mode
        self.encoder = itinerary.RouteEncoder()
        self.propose = lru_cache(maxsize=5)(lambda memory,goal: worlds(memory,goal,edges))
        self.inputs = lru_cache(maxsize=96)(self._inputs)
        self.device = next(net.mix.parameters()).device

    def _inputs(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        f,p = self.encoder.encode(view)
        with torch.no_grad():
            scores = (torch.from_numpy(p)+self.net.base.adjust(torch.from_numpy(f)).squeeze(-1)).numpy()
        action,kind = np.unravel_index(scores.argmax(),scores.shape)
        base = scores[:,kind].copy()
        feat = np.zeros((8,14),np.float32)
        rule = np.zeros(8,np.float32)
        neutral = (base,feat,rule,0,int(kind),int(action))
        if self.mode=="off" or (kind==1 and view.fuel_distance==0) or (kind==2 and view.repair_distance==0):
            return neutral
        x,y = view.position
        w = len(view.memory[0])
        pos = y*w+x
        goal = (y+view.dy)*w+x+view.dx
        proposed = self.propose(view.memory,goal)
        if proposed is None:
            return neutral
        strength,style,fields = proposed
        legal = p[:,kind]>-9000.
        if not legal.any():
            return neutral
        dest = np.where(legal,pos+OFFSETS[:,1]*w+OFFSETS[:,0],pos)
        distance = fields[:,kind,:][:,dest]
        distance[:,~legal] = np.inf
        valid = np.isfinite(fields[:,kind,pos]) & np.isfinite(distance).any(axis=1)
        if not valid.any():
            return neutral
        errors = np.zeros(4)
        readings = [None,view.fuel_distance,view.repair_distance]
        for k in (1,2):
            if readings[k] is not None:
                errors += np.minimum(15.,np.abs(fields[:,k,pos]-readings[k]))
        weight_errors = np.zeros_like(errors) if self.mode=="no_sensors" else errors
        weights = np.where(valid,np.exp(-(weight_errors-weight_errors[valid].min())/2.),0.)
        weights /= weights.sum()
        # Invalid worlds have zero posterior mass. Every valid world retains
        # its own door instead of averaging binary maps before planning.
        gaps = np.minimum(distance,1e4)
        gaps = np.clip(gaps-gaps.min(axis=1,keepdims=True),0,3)
        votes = gaps==0
        vote = weights@votes
        mean = weights@gaps
        variance = weights@np.square(gaps-mean)
        if np.ptp(mean[legal])<1e-5:
            return neutral
        strength *= min(1.,valid.sum()/2.)
        discrepancy = min(1.,errors[valid].min()/10)
        rule[legal] = -3.1*strength*mean[legal]
        feat[:,:4] = -gaps.T/3
        feat[:,4] = vote
        feat[:,5] = mean/3
        feat[:,6] = np.sqrt(variance)/2
        feat[:,7] = discrepancy
        feat[:,8] = float(style=="lane")
        feat[:,9] = strength
        feat[:,10] = np.clip((base-base.max())/4,-2,0)
        feat[:,11] = f[:,kind,13]
        feat[:,12] = weights.max()
        feat[:,13] = float(kind!=0)
        feat[~legal] = 0
        return base,feat,rule,1 if style=="barrier" else 2,int(kind),int(action)

    def logits(self,inputs):
        base,feat,rule,*_ = inputs
        return self.net(torch.from_numpy(base).to(self.device),torch.from_numpy(feat).to(self.device),
                        torch.from_numpy(rule).to(self.device))

    @torch.no_grad()
    def __call__(self,view):
        return MOVES[int(self.logits(self.inputs(view)).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net = Network()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(net.eval())

