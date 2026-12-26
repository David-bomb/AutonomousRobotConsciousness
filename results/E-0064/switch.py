"""A program chosen from permanent landmarks can switch once as the public map grows."""
from functools import lru_cache
import math
import numpy as np
from scipy import ndimage
import torch
from torch import nn

from policy import BlindView,MOVES
import itinerary_base
import guard_base
import service_expert
import strip_expert
from landmarks import static_features


PROGRAMS=tuple((i,i,-1) for i in range(4))+tuple((prefix,tail,gate) for prefix in (0,1)
                                                 for tail in (2,3) for gate in range(3))


@lru_cache(maxsize=30)
def visible_flags(memory,goal):
    h=len(memory);w=len(memory[0])
    cells=np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(h,w)
    observed=cells!=ord("?")
    station=(cells==ord("F"))|(cells==ord("R"))
    area=int((observed&~station).sum())>=2*math.ceil(math.sqrt(h*w))
    complete=ndimage.minimum_filter(observed.astype(np.uint8),size=3,mode="constant",cval=1)
    service=bool((station&complete.astype(bool)).any())
    roads=observed&(cells!=ord("#"))
    roads[goal[1],goal[0]]=True
    labels,_=ndimage.label(roads)
    return area,service,labels==labels[goal[1],goal[0]]


def flags(v):
    if type(v) is not BlindView:raise TypeError("expected BlindView")
    x,y=v.position
    area,service,connected=visible_flags(v.memory,(x+v.dx,y+v.dy))
    return area,service,bool(connected[y,x])


@lru_cache(maxsize=30)
def permanent(memory):
    return tuple(line.translate(str.maketrans({".":"?","#":"?","B":"?"})) for line in memory)


def expert_index(program,detected):
    prefix,tail,gate=PROGRAMS[program]
    return tail if gate>=0 and detected[gate] else prefix


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(70,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,16))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.experts=nn.ModuleList((itinerary_base.Network(),guard_base.PhysicalNet(),
                                    service_expert.Network(),strip_expert.Model())).requires_grad_(False)
        self.register_buffer("count",torch.tensor(16))

    def forward(self,x):return self.net(x)[...,:int(self.count)]


def drivers(m):
    return (itinerary_base.Policy(m.experts[0]),guard_base.GuardedPolicy(m.experts[1]),
            service_expert.Policy(m.experts[2]),strip_expert.Policy(m.experts[3]))


class Policy:
    def __init__(self,m):
        self.model=m.eval();self.drivers=drivers(m);self.key=None;self.program=None

    @torch.no_grad()
    def program_for(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,y=v.position;key=(permanent(v.memory),x+v.dx,y+v.dy)
        if key!=self.key:
            device=next(self.model.net.parameters()).device
            features=torch.as_tensor(static_features(v),dtype=torch.float32,device=device)
            self.program=int(self.model(features).argmax());self.key=key
        return self.program

    def __call__(self,v):
        chosen=self.program_for(v)
        return self.drivers[expert_index(chosen,flags(v))](v)


def load_policy(weights_path):
    m=Model();m.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(m)
