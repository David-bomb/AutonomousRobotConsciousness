"""E91 physical proposal and support-restricted actor. Deployment receives only BlindView."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCES=HERE.parent/"E-0079"
sys.path[:0]=[str(SOURCES),str(HERE.parent/"E-0018"),str(ROOT)]
import service_expert
from policy import MOVES, BlindView
sys.path.insert(0,str(HERE))

BASE=HERE.parent/"E-0041/runs/Y05/frozen.pt"
OFFSETS=tuple(m.value for m in MOVES)

def mlp(outputs):
    return nn.Sequential(nn.Linear(45,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,outputs))

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=mlp(2)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        y=self.net(x)
        return torch.stack((y[...,0],y[...,1]+.35*x[...,27]),dim=-1)

@lru_cache(maxsize=256)
def memory_stats(memory):
    chars="".join(memory)
    return (1-chars.count("?")/len(chars),np.log1p(chars.count("F"))/4,np.log1p(chars.count("R"))/4)

def legal_moves(window):
    return [i for i,(dx,dy) in enumerate(OFFSETS)
            if all(window[y][x] not in "#?" for x,y in ((1+dx,1+dy),(1+dx,1),(1,1+dy)))]

def projected_pair(a,b,allowed):
    if not allowed:
        return a,a,True
    pair=[i for i in (a,b) if i in allowed]
    return (pair[0],pair[-1],len(pair)<2) if pair else (allowed[0],allowed[0],True)

class Public:
    def __init__(self):
        self.source=service_expert.Network()
        self.source.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
        self.source.eval()
        self.encoder=service_expert.Encoder(self.source)
        self.encode=lru_cache(maxsize=512)(self._encode)

    @torch.inference_mode()
    def _encode(self,v):
        if type(v) is not BlindView:
            raise TypeError("Standard BlindView required")
        ctx,prior,acts=self.encoder.encode(v)
        anchor=int(self.source(*map(torch.from_numpy,(ctx,prior,acts))).argmax())
        a,b,exception=projected_pair(int(acts[0]),int(acts[1]),legal_moves(v.window))
        alt=int(a!=b and anchor==b)
        h,w=len(v.memory),len(v.memory[0])
        px,py=v.position
        fresh=v.last_move is None
        prev=(0,0) if fresh else v.last_move.value
        here=v.memory[py][px]
        def distance(d):
            return -1. if d is None else min(3.,d/50)
        k=int(ctx[:3].argmax()) if ctx[:3].any() else 3
        ax,ay=OFFSETS[a];bx,by=OFFSETS[b]
        bucket=((k*2+int(fresh))*2+int(ax*bx+ay*by<0))*2+int(here in "FR")
        x=np.zeros(45,np.float32)
        x[:10]=ctx
        x[10+a]=x[18+b]=1
        x[26]=np.clip(prior[1],-5,5)/5 if a!=b else 0
        x[27]=1 if alt else -1
        x[28:]=(w/64,h/64,px/max(1,w-1),py/max(1,h-1),v.dx/max(1,w-1),v.dy/max(1,h-1),
                distance(v.fuel_distance),distance(v.repair_distance),fresh,-1 if v.moved is None else int(v.moved),
                *prev,*memory_stats(v.memory),here=="F",here=="R")
        return x,(a,b),bucket,alt,exception

def mask_for(pair,bucket,anchor,support):
    a,b=pair
    if a==b:return (True,False)
    m=tuple(bool(z) for z in support[bucket])
    return m if any(m) else (not bool(anchor),bool(anchor))

class Policy:
    def __init__(self,head,support,mode,public=None):
        self.head=head.eval()
        self.support=support
        self.mode=mode
        self.public=public if public is not None else Public()

    @torch.inference_mode()
    def __call__(self,v):
        x,pair,bucket,anchor,_=self.public.encode(v)
        if self.mode=="base":return MOVES[pair[anchor]]
        allowed=mask_for(pair,bucket,anchor,self.support)
        if not all(allowed):return MOVES[pair[int(allowed[1])]]
        return MOVES[pair[int(self.head(torch.from_numpy(x)).argmax())]]

def load_policy(weights_path):
    state=torch.load(weights_path,map_location="cpu",weights_only=True)
    model=Actor()
    model.load_state_dict(state["head"])
    return Policy(model,state["support"].numpy(),state["mode"])
