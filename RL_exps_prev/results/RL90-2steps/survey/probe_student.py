"""Matched small action-value heads for earlier alternatives with and without shared future observations."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from composed import late_scores
from first_refuel import no_prior_fuel
from global_atlas import parent
from goal_model import HERE,observed_input
from maze.grid import destination
from maze.interface import Move

MOVES=tuple(Move)
DIR=np.asarray([m.value for m in MOVES],np.int32)


def fields(x,q):
    pix=x[:625].reshape(25,25);z=x[625:].astype(float)-100
    features=[];f,h=z[22:24];df,dr=z[10:12]
    points=z[:10].reshape(5,2)
    for a,(dx,dy) in enumerate(DIR):
        forward=points@np.array([dx,dy]);side=points@np.array([-dy,dx])
        distance=np.abs(points).sum(axis=1)
        rays=[]
        for k in (1,2,3,4):
            for offset in (-1,0,1):
                tile=pix[12+k*dy+offset*dx,12+k*dx-offset*dy]
                rays.extend((tile==0,tile==1 or tile==3))
        features.append([q[a]/6,q[a]==0,*forward/28,*np.abs(side)/28,*distance/40,
                         np.sign(dx)*z[14]+np.sign(dy)*z[15],abs(dx*dy),df/30,dr/30,f/70,h/70,
                         (f-df)/25,(2*h-dr)/35,z[12]/3,z[13]/3,*(z[16:18]),*rays])
    return np.asarray(features,np.float32).clip(-5,5)


class Head(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,x):
        return self.layers(x).squeeze(-1)


@lru_cache(1)
def models():
    state=torch.load(HERE/"early-probe-heads.pt",map_location="cpu",weights_only=True)
    result=[]
    for weights in state["models"]:
        m=Head(state["width"]);m.load_state_dict(weights);result.append(m.eval().requires_grad_(False))
    return result


@lru_cache(2048)
@torch.inference_mode()
def predict(v,pair):
    q=parent().adjust(v,pair);x,perm=observed_input(v,pair)
    canon=np.empty(8,np.float32);canon[perm]=np.clip(q-q.max(),-12,0)
    data=torch.from_numpy(fields(x[0],canon))
    votes=np.asarray([m(data).sigmoid().numpy()[perm] for m in models()])
    return votes.reshape(2,2,8).mean(0)


def options():
    return [(0,0.)]+[(mode,margin) for mode in (1,2,3,4) for margin in (.08,.18,.32)]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,margin=params
    if not mode or late or min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>15:return q,late
    if mode==4 and not no_prior_fuel(v.memory,v.position,v.fuel):return q,late
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES]);own=int(q.argmax())
    if legal.sum()<2 or not legal[own]:return q,late
    shallow,deep=predict(v,pair);pred=shallow if mode==1 else deep
    best=pred[legal].max()
    if best-pred[own]<margin:return q,late
    choices=legal & (pred>=best-.015)
    if mode==3:
        choices &= shallow>=shallow[legal].max()-.015
        if not choices.any():return q,late
    return np.where(choices,q,-1.e12),late
