"""Observable action ranking distilled from training routes with uncertain future junctions."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from path_model import data
from rescue_model import reference
from policy import HERE,MOVES
from maze.grid import destination

class Risk(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,10))
    def forward(self,x,mask):
        h=self.edge(x);joined=h.masked_fill(~mask[:,:,None],-1.e4).amax(1,keepdim=True)
        return self.head(torch.cat([h,joined.expand_as(h)],2))

@lru_cache(1)
def model():
    pack=torch.load(HERE/"fork-risk.pt",weights_only=True,map_location="cpu")
    net=Risk(pack["dim"]);net.load_state_dict(pack["state"]);return net.eval().requires_grad_(False)

@lru_cache(4096)
@torch.inference_mode()
def forecasts(v,pair):
    x,m,_=data(v,pair)
    z=model()(torch.from_numpy(x[None]),torch.from_numpy(m[None]))[0]
    probs=z[:,:5].sigmoid().numpy()
    preference=z[:,5:].numpy()
    return probs,np.exp((preference-preference[m].max(0,keepdims=True)).clip(-20,0))

def options():
    return [(0.,0.,0.,0.),(.5,.2,1.,.4),(.9,.35,1.,.8),(1.6,.45,1.,1.2),(.65,.4,2.,.5),
            (1.2,.4,2.,.8),(2.2,.50,2.,1.),(1.4,.65,3.,1.),(.8,.8,3.,.8),(2.2,.2,4.,.5)]

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    q,mask,_,_,_=reference(v,pair)
    mass,expert,stage,penalty=theta
    if not mass:return q
    survive,pref=forecasts(v,pair);k=int(stage)
    possible=.25*survive[:,0]+.5*survive[:,k]+.25*survive[:,-1]
    vulnerability=(survive[:,0]-survive[:,k]).clip(0,1)
    adjusted=q+mass*possible+expert*pref[:,k]-penalty*vulnerability
    return np.where(mask,adjusted,-1.e6)
