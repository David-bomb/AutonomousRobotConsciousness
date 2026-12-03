"""Ordinary-input action values trained on physically indistinguishable alternative mazes."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from recovery_student import Recovery,rotate,action_map
from goal_model import HERE,observed_input
from composed import correction,late_scores
from global_atlas import parent


class Twin(Recovery):
    def __init__(self):
        super().__init__()
        self.head[-1]=nn.Linear(64,4)


@lru_cache(2)
def trained(origin):
    model=Twin()
    model.load_state_dict(torch.load(HERE/("twin-"+origin+".pt"),weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def prediction(v,pair,origin):
    row,perm=observed_input(v,pair)
    q=parent().adjust(v,pair);base=np.empty(8,np.float32);base[perm]=np.clip(q-q.max(),-12,0)
    outputs=[]
    for t in (0,2):
        m=action_map(t);turned=np.empty(8,np.float32);turned[m]=base
        logits=trained(origin)(rotate(torch.from_numpy(row),t),torch.from_numpy(turned[None]))[0,m]
        outputs.append(logits.numpy()[perm])
    return np.mean(outputs,axis=0)


def options():
    return [(0,0.)]+[(mode,gain) for mode in (1,2,3,4) for gain in (.45,1.2,3.)]


def scores(v,pair,params):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair);mode,gain=params;legal=q>-1e5
    if not mode or legal.sum()<2 or max(v.fuel,v.health)>=95:return q,False
    z=prediction(v,pair,"original" if mode==1 else "augmented")
    own=q.argmax()
    if mode in (1,2) and z[own,0]>.8:return q,False
    p=1/(1+np.exp(-np.clip(z,-25,25)))
    prior=np.clip(q-q[own],-6,0)
    value=.7*z[:,0]+.3*z[:,1]
    if mode==3:
        value=.45*z[:,0]+.15*z[:,1]+.40*z[:,2]
    elif mode==4:
        best=np.where(legal,value,-1e6).argmax()
        if p[best,2]<=p[own,3]-.12:return q,False
    return np.where(legal,prior+gain*np.clip(value-value[legal].max(),-8,0),-1e6),False
