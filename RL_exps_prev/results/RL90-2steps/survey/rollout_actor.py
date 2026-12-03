"""Small action-value residual over previous frozen early policies, trained on paired physical returns."""
from functools import lru_cache
import os
import numpy as np
import torch
from torch import nn
from policy import HERE,MOVES
from panel import portfolio
from fusion import fields
from mission import service_values
from guard_policy import counts
from maze.grid import destination

@lru_cache(8192)
def design(v,pair):
    legal,soft,choices,slackmin=portfolio(v,pair)
    mask,own,viable,expert,pathgrad,image,evidence=fields(v,pair)
    order=service_values(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    slack=stock-d;priority=-slack/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    permitted=mask.copy()
    if slack.min()<=18:
        c=counts(v,pair);possible=c[:,1]>0
        if possible.any():permitted&=possible
        fr=c[:,1:]/np.maximum(1,c[:,0,None])
    else:fr=np.ones((8,3))
    baseq=.8*(pathgrad@mix)+.7*viable+.3*expert;baseq[own]+=.52
    # Continuous expert margin and per-expert agreement remain available even when argmax ties.
    baseq-=baseq[permitted].max()
    score=np.where(permitted,baseq,-1.e6)
    selectable=np.zeros(8,dtype=bool)
    for a in [*choices,int(score.argmax())]:selectable[a]=True
    for k in range(2):
        if d[k]>0 and (slack[k]<12 or mix[k]>.45):
            evidence_rank=.42*pathgrad[:,k]+.58*image[:,k]+.65*evidence[:,k,0]
            selectable[np.where(permitted,evidence_rank,-1.e6).argmax()]=True
    selectable&=permitted
    old=np.array([-1 if z is None else z for z in pair])
    stock_info=np.r_[stock/100,d/45,np.clip(slack/8,-4,4),np.clip((stock[::-1]-2*d-d[::-1])/15,-4,4),
                     mix,np.where(old>=0,old-d,0),(old>=0),order.flatten(),legal.sum()/8]
    prev=v.last_move.value if v.moved else (0,0)
    local=np.array([[m.value==prev,m.value==(-prev[0],-prev[1]),abs(m.value[0]*m.value[1])] for m in MOVES])
    vote=np.stack([np.arange(8)==a for a in choices],axis=1)
    z=np.column_stack([baseq.clip(-4,0),soft.T,vote,viable,expert,pathgrad,image,evidence[:,:,0],
                       evidence[:,:,1],fr,local,np.tile(stock_info,(8,1))]).astype("f4")
    z[~legal]=0
    return z,selectable,baseq

class Actor(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,legal):
        edge=self.edge(x);ctx=edge.masked_fill(~legal[:,:,None],-1.e4).amax(1,keepdim=True)
        # Bounded residual keeps extrapolated actions close to the trained ancestor.
        delta=self.head(torch.cat([edge,ctx.expand_as(edge)],2)).squeeze(-1)
        return (x[:,:,0]+.9*delta.tanh()).masked_fill(~legal,-1.e6)

class PhysicalActor:
    def __init__(self,path=None):
        self.net=None
        if path is not None:
            pack=torch.load(path,map_location="cpu",weights_only=True)
            self.net=Actor(pack["dim"]);self.net.load_state_dict(pack["state"]);self.net.eval().requires_grad_(False)
    @torch.inference_mode()
    def values(self,v,pair):
        x,mask,q=design(v,pair)
        if self.net is not None and mask.sum()>1:
            q=self.net(torch.from_numpy(x[None]),torch.from_numpy(mask[None]))[0].numpy()
        return np.where(mask,q,-1.e6),x,mask

@lru_cache(1)
def loaded():
    return PhysicalActor(HERE/os.environ.get("RL90_ACTOR","episode-actor.pt"))

@lru_cache(4096)
def response(v,pair):return loaded().values(v,pair)

def options():return [(s,) for s in (0.,.35,.65,1.,1.4,1.9)]

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    q,x,mask=response(v,pair);baseq=x[:,0]
    return np.where(mask,baseq+theta[0]*(q-baseq),-1.e6)
