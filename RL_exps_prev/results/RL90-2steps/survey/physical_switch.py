"""Estimate the terminal value of alternate legal moves at actual wave 4 disagreements."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from policy import HERE,MOVES
from goal_model import observed_input
from vector_policy import ActorCritic
from identity_model import predictions
from rescue_model import reference
sys.path.insert(0,str(HERE.parent/"fuelreturn"))
from runtime import frozen_posteriors,early_score,late
from fuel_policy import load as post


@lru_cache(1)
def fixed():
    return post()


@lru_cache(2)
def actor(name):
    net=ActorCritic();net.load_state_dict(torch.load(HERE/name,map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)


def absolute(q,mask):
    return (q-q[mask].max()).clip(-4,0)


@lru_cache(2048)
@torch.inference_mode()
def candidates(v,pair):
    legal,own,viable,preference,nearest=frozen_posteriors(v,pair)
    base=fixed().adjust(v,pair,early_score(v,pair),False)
    base_index=int(base.argmax())
    x,perm=observed_input(v,pair)
    value1=actor("vector-actor.pt")(torch.from_numpy(x))[0][0].numpy()[perm]
    value2=actor("branch-actor.pt")(torch.from_numpy(x))[0][0].numpy()[perm]
    grad,length,success,margin=predictions(v,pair)
    pilot=reference(v,pair)[0]
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    safety=stock-d
    urgent=int(safety[1]<safety[0])
    context=np.r_[d/40,stock/100,safety.clip(-15,30)/15,
                  [v.dx/40,v.dy/40,len(v.memory)/40,len(v.memory[0])/40],
                  np.asarray(length)/80,success.flatten(),np.clip(margin/30,-2,2).flatten()]
    b=absolute(base,legal);a1=absolute(value1,legal);a2=absolute(value2,legal)
    feat=np.column_stack([b,absolute(pilot,legal),a1,a2,viable,absolute(preference,legal),
           nearest,grad,np.eye(8)[own],np.eye(8)[base_index],
           np.tile(context,(8,1))]).astype(np.float32)
    feat[~legal]=0
    # Each proposal is fixed before seeing episode outcomes and receives the same observations.
    ordered=[b+.37*a1,b+.37*a2,b+1.6*nearest[:,0],b+1.35*nearest[:,urgent],
             b+1.2*grad[:,-1],absolute(pilot,legal),a1,a2,nearest[:,0],nearest[:,urgent]]
    proposals=[]
    for z in ordered:
        a=int(np.where(legal,z,-1.e9).argmax())
        if a!=base_index and a not in proposals:proposals.append(a)
    return base,legal,feat,proposals


@lru_cache(8192)
def wave(v,pair):
    final=late().decide(v,pair);is_late=final is not None
    base=final if is_late else early_score(v,pair)
    return int(fixed().adjust(v,pair,base,is_late).argmax()),is_late


class Switch(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(.12),nn.Linear(72,40),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(80,40),nn.SiLU(),nn.Linear(40,1))

    def forward(self,x,m):
        z=self.edge(x);summary=z.masked_fill(~m[:,:,None],-1.e4).amax(1,keepdim=True)
        return self.read(torch.cat([z,summary.expand_as(z)],2)).squeeze(2)


@lru_cache(1)
def model():
    pkg=torch.load(HERE/"physical-switch.pt",map_location="cpu",weights_only=True)
    net=Switch(pkg["dim"]);net.load_state_dict(pkg["state"]);return net.eval().requires_grad_(False)


def options():
    return [100.,.25,.6,1.,1.5,2.,2.8,3.5,4.5]


@torch.inference_mode()
def scores(v,pair,cut):
    final=late().decide(v,pair)
    if final is not None:return fixed().adjust(v,pair,final,True),True
    q,legal,feat,alts=candidates(v,pair)
    if not alts or cut>=100:return q,False
    estimates=model()(torch.from_numpy(feat[None]),torch.from_numpy(legal[None]))[0].numpy()
    parent=int(q.argmax());q=q.copy()
    best=max(alts,key=estimates.__getitem__)
    if estimates[best]>estimates[parent]+cut:q[best]=q[parent]+1.
    return q,False
