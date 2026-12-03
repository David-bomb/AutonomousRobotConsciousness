"""Predict when the incumbent move would irrevocably lose a physical route to the exit."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from directional import DirectionNet,rotate,action_map
from goal_model import HERE,observed_input
from composed import correction,late_scores
from global_atlas import parent


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=DirectionNet()
        self.head=nn.Sequential(nn.Linear(97,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,image,baseline):
        local=self.body.action[:-1](self.body.tokens(image))
        global_features=local.amax(1,keepdim=True).expand_as(local)
        return self.head(torch.cat((local,global_features,baseline.clamp(-8,0)[:,:,None]/4),2))


@lru_cache(1)
def trained():
    net=Recovery()
    net.load_state_dict(torch.load(HERE/"recovery-student.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def estimate(v,pair):
    q=parent().adjust(v,pair)
    image,perm=observed_input(v,pair)
    base=np.empty(8,np.float32);base[perm]=np.clip(q-q.max(),-12,0)
    scores=[]
    for t in (0,2):
        mapping=action_map(t);turned=np.empty(8,np.float32);turned[mapping]=base
        z=trained()(rotate(torch.from_numpy(image),t),torch.from_numpy(turned[None]))[0,mapping]
        scores.append(z.numpy()[perm])
    return (scores[0]+scores[1])/2


def options():
    return [(0.,0)]+[(strength,mode) for mode in (0,1,2) for strength in (.4,1.,2.,5.)]


def scores(v,pair,params):
    final=late_scores(v,pair,1)
    if final is not None:return correction().adjust(v,pair,final,True),True
    q=parent().adjust(v,pair);gain,mode=params;mask=q>-1e5
    if not gain or max(v.fuel,v.health)>=95 or mask.sum()<2:return q,False
    z=estimate(v,pair)
    ok=1/(1+np.exp(-np.clip(z[:,0],-20,20)))
    own=int(q.argmax())
    if mode==0 and ok[own]>.45 or mode==1 and ok[own]>.72:return q,False
    bounded=np.stack([np.clip(z[:,k]-z[mask,k].max(),-6,0) for k in range(3)],1)
    rank=bounded@np.array([.76,.14,.10] if mode==0 else [.55,.25,.2] if mode==1 else [.28,.36,.36])
    return np.where(mask,q+gain*rank,-1e6),False
