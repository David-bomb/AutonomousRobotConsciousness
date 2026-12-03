"""Infer remaining travel-time distributions anew from a single BlindView."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from policy import MOVES, BlindView
from route_base import RouteEncoder, Network as Itinerary

UPPER = (2,4,7,10,15,21,30,42,58,77,100,130,165,200)
DIM = 17 + 2*12


def context(view, geometry):
    x,y = view.position
    h,w = len(view.memory),len(view.memory[0])
    goal = (y+view.dy)*w+x+view.dx
    estimated,known,sites,kinds,seen,_,_ = geometry(view.memory,goal)
    cell = np.frombuffer("".join(view.memory).encode("ascii"),np.uint8).reshape(h,w)
    wall = cell == ord("#")
    unknown = cell == ord("?")
    open_road = ~wall & ~unknown
    pos = y*w+x
    observed = ~unknown
    marks = (cell==ord("F")) | (cell==ord("R"))
    discovered = observed & ~marks
    ys,xs = np.nonzero(discovered)
    distance = np.maximum(np.abs(xs-x),np.abs(ys-y))
    covered = ndimage.convolve(unknown.astype(np.int16),np.ones((3,3),np.int16),mode="constant")==0
    centers = open_road & covered
    reverse = 0 if view.last_move is None or not view.moved else 1
    values = [
        w/50,h/50,observed.mean(),open_road.sum()/max(1,observed.sum()),
        np.log1p(discovered.sum())/7,np.log1p(centers.sum())/6,
        np.log1p((open_road&~covered).sum())/6, (xs.max()-xs.min()+1)/w if len(xs) else 0,
        (ys.max()-ys.min()+1)/h if len(ys) else 0,
        distance.max()/50 if len(xs) else 0, distance.mean()/30 if len(xs) else 0,
        np.hypot(view.dx,view.dy)/50,min(3,estimated[0,pos]/50),
        float(known[0,pos]<5000),reverse,
        np.log1p((~unknown & wall).sum())/7,
        np.log1p(marks.sum())/4,
    ]
    n_road = ndimage.convolve(open_road.astype(np.int16),np.ones((3,3),np.int16),mode="constant")
    for k,sensor in ((1,view.fuel_distance),(2,view.repair_distance)):
        ids = np.flatnonzero(kinds==k)
        targets = sites[ids]
        covered_here = centers.ravel()[targets]
        target_dist = known[ids,pos]
        near = target_dist[target_dist<5000]
        anchor_dist = target_dist[covered_here & (target_dist<5000)]
        previous_service = False
        if reverse:
            dx,dy = view.last_move.value
            previous_service = view.memory[y-dy][x-dx] == "FR"[k-1]
        values.extend((
            min(2.,len(targets)/6), sensor is not None, 0 if sensor is None else min(3,sensor/45),
            seen[k], float(sensor==0),previous_service,
            covered_here.sum()/max(1,len(targets)),
            float(len(near)>0),min(3.,near.min()/40) if len(near) else 3.,
            min(3.,anchor_dist.min()/40) if len(anchor_dist) else 3.,
            (n_road.ravel()[targets]>=4).sum()/max(1,len(targets)),
            float(sensor is not None and len(near)>0 and near.min()==sensor),
        ))
    return np.asarray(values,np.float32)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = Itinerary().requires_grad_(False)
        self.stock = nn.Sequential(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                   nn.Linear(64,2*len(UPPER)))
        self.risk = nn.Parameter(torch.tensor([2.,2.,.12]))
        self.register_buffer("upper",torch.tensor(UPPER,dtype=torch.float32))
        self.register_buffer("marginal",torch.ones(2,len(UPPER))/len(UPPER))
        self.register_buffer("strength",torch.tensor(0.))

    def stock_logits(self,obs):
        return self.stock(obs).reshape(*obs.shape[:-1],2,len(UPPER))

    def forward(self,obs,scores,times,*,constant=False):
        posterior = self.stock_logits(obs).softmax(-1)
        if constant:
            posterior = self.marginal.expand_as(posterior)
        lower = torch.cat((self.upper.new_zeros(1),self.upper[:-1])) + 1
        delay = times[..., :2].clamp_min(0).unsqueeze(-1)
        survive = ((self.upper-delay+1)/(self.upper-lower+1)).clamp(0,1)
        survive = (survive*posterior.unsqueeze(-3).unsqueeze(-3)).sum(-1)
        old_risk = times[...,2:].sum(-1).clamp(0,60)
        adjustment = (survive.clamp_min(.015).log()*self.risk[:2].clamp(.05,6)).sum(-1)
        adjustment = adjustment + self.risk[2].clamp(0,.35)*old_risk
        return (scores + self.strength*adjustment).amax(dim=-1)


class Encoder:
    def __init__(self,net):
        self.net = net
        self.route = RouteEncoder()
        self.encode = lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        feat,prior,times = self.route.encode(view)
        device = next(self.net.base.parameters()).device
        scores = torch.as_tensor(prior,device=device) + self.net.base.adjust(
            torch.as_tensor(feat,device=device)).squeeze(-1)
        obs = context(view,self.route.geometry)
        return obs,scores.cpu().numpy(),times


class Policy:
    def __init__(self,net,constant=False):
        self.net=net
        self.encoder=Encoder(net)
        self.constant=constant

    @torch.no_grad()
    def __call__(self,view):
        data=self.encoder.encode(view)
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in data),constant=self.constant).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
