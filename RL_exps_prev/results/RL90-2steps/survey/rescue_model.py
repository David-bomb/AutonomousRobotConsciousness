"""An observation-only correction trained by the number of interventions needed for a physical finish."""
from functools import lru_cache
import os
import numpy as np
import torch
from torch import nn
from path_model import PathHead,data
from policy import HERE,MOVES,prior
from maze.grid import destination

@lru_cache(1)
def ancestor():return PathHead(HERE/"path-pilot.pt")

@lru_cache(8192)
def reference(v,pair):
    mask,own,viable,expert,grad=ancestor().estimate(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    priority=-(stock-d)/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    exp=np.exp((expert-expert[mask].max()).clip(-20,0))
    q=.8*(grad@mix)+.7*viable+.3*exp;q[own]+=.52
    return np.where(mask,q,-1.e6),mask,viable,exp,grad

@lru_cache(2048)
def features(v,pair):
    from terrain_model import distribution
    from mission import service_values
    q,mask,viable,expert,grad=reference(v,pair)
    actual=prior.evidence(v,pair)
    x=data(v,pair)[0]
    patch,count=distribution(v,pair)
    image=learned_image().gradients(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    order=service_values(v,pair)
    ctx=np.r_[np.log1p(count.flatten()).clip(0,15)/10,order.flatten(),(stock-d).clip(-12,20)/10,
              len(v.memory)/40,len(v.memory[0])/40]
    z=np.column_stack([np.maximum(-4,q-q[mask].max()),x,viable,expert,grad,image,
                       actual[:,:,0],actual[:,:,1],patch.reshape(8,-1),np.tile(ctx,(8,1))]).astype("f4")
    z[~mask]=0
    return z,mask

@lru_cache(1)
def learned_image():
    from spatial_model import SensorImage
    return SensorImage(HERE/"spatial-hard.pt")

class Rescue(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.10),nn.Linear(96,48),nn.SiLU())
        self.adjust=nn.Sequential(nn.Linear(96,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x,m):
        z=self.edge(x);ctx=z.masked_fill(~m[:,:,None],-1.e4).amax(1,keepdim=True)
        return self.adjust(torch.cat([z,ctx.expand_as(z)],2)).squeeze(2)

@lru_cache(1)
def trained():
    pkg=torch.load(HERE/os.environ.get("RL90_RESCUE","rescue.pt"),weights_only=True,map_location="cpu")
    n=Rescue(pkg["dim"]);n.load_state_dict(pkg["state"]);return n.eval().requires_grad_(False)

def options():return [(k,t) for k,t in ((0,99),(.18,99),(.35,99),(.60,99),(.85,99),(1.1,99),(.6,6),(.85,12),(1.2,4))]

@lru_cache(4096)
@torch.inference_mode()
def delta(v,pair):
    x,m=features(v,pair);return trained()(torch.from_numpy(x[None]),torch.from_numpy(m[None]))[0].numpy()

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    q,_,_,_,_=reference(v,pair);scale,cut=theta
    if not scale or min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>cut:return q
    return np.where(legal,q+scale*delta(v,pair),-1.e6)
