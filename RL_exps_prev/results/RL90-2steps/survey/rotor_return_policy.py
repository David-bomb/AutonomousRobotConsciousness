"""Estimate the physical value of fuel- and repair-seeking continuations from ordinary input."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from global_atlas import Atlas,HERE,features,parent
from composed import correction,late_scores


class RouteAtlas(Atlas):
    def __init__(self):
        super().__init__()
        self.read[-1]=nn.Linear(self.read[-1].in_features,12)


@lru_cache(1)
def network():
    obj=RouteAtlas()
    obj.load_state_dict(torch.load(HERE/"rotor-return.pt",map_location="cpu",weights_only=True))
    return obj.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def estimates(v,pair):
    x,z=features(v,pair)
    _,ev=network()(torch.from_numpy(x[None]),torch.from_numpy(z[None]))
    return ev[0].reshape(8,2,6).sigmoid().numpy()


def options():
    return [(0.,0,0)]+[(gain,limit,method) for limit in (3,10,99)
                        for gain,method in ((1.,0),(2.5,0),(3.5,1),(5.,2))]


def scores(v,pair,config):
    final=late_scores(v,pair,1)
    if final is not None:return correction().adjust(v,pair,final,True),True
    q=parent().adjust(v,pair)
    gain,limit,method=config
    slack=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    legal=q>-1.e5
    if not gain or slack>limit or legal.sum()<2:return q,False
    z=estimates(v,pair)
    if method==0:value=.50*z[:,:,0]+.30*z[:,:,4]+.20*z[:,:,5]
    elif method==1:value=.30*z[:,:,0]+.50*z[:,:,5]+.20*z[:,:,4]
    else:value=.55*z[:,:,0]+.30*z[:,:,2]+.15*z[:,:,3]
    by_move=value.max(1)
    own=int(q.argmax())
    relative=np.clip((q-q[own])/max(.35,float(q[legal].std())),-6,0)
    return np.where(legal,relative+gain*(by_move-by_move[own]),-1.e6),False
