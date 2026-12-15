"""Distil early actions of the adapted stateful navigator into the ordinary observation."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from composed import correction,late_scores
from directional import DirectionNet,rotate,action_map
from goal_model import HERE,observed_input
from global_atlas import parent


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=DirectionNet()
        self.readout=nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,2))

    def forward(self,x):
        parts=self.body.action[:-1](self.body.tokens(x))
        return self.readout(torch.cat([parts,parts.amax(dim=1,keepdim=True).expand_as(parts)],dim=2))


@lru_cache(1)
def net():
    model=Student()
    model.load_state_dict(torch.load(HERE/"tutor-student.pt",map_location="cpu",weights_only=True))
    return model.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def estimate(view,pair):
    image,perm=observed_input(view,pair)
    x=torch.from_numpy(image)
    p=net()(torch.cat((x,rotate(x,2))))
    return ((p[0]+p[1,action_map(2)])/2).numpy()[perm]


def options():
    return [(0.,0)]+[(gain,head) for head in (0,1,2) for gain in (.15,.4,.9,2.)]


def scores(v,pair,params):
    final=late_scores(v,pair,1)
    if final is not None:return correction().adjust(v,pair,final,True),True
    q=parent().adjust(v,pair)
    gain,head=params
    legal=q>-1e5
    if not gain or legal.sum()<2 or max(v.health,v.fuel)>=92:return q,False
    pred=estimate(v,pair)
    z=pred[:,head] if head<2 else pred.mean(1)
    if head==2 and np.where(legal,pred[:,0],-1e6).argmax()!=np.where(legal,pred[:,1],-1e6).argmax():
        return q,False
    return np.where(legal,q+gain*np.clip(z-z[legal].max(),-8,0),-1e6),False
