"""Neural estimates for the initial partial-map decisions where stocks are still small."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from directional import DirectionNet,rotate,action_map
from goal_model import HERE,observed_input
from composed import correction,early_score,late_scores


class OpeningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=DirectionNet()
        self.out=nn.Sequential(nn.Linear(96,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,12))

    def forward(self,x):
        edge=self.body.action[:-1](self.body.tokens(x))
        ctx=edge.amax(1,keepdim=True)
        return self.out(torch.cat([edge,ctx.expand_as(edge)],2))


@lru_cache(1)
def network():
    net=OpeningNet();net.load_state_dict(torch.load(HERE/"opening.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def estimates(v,pair):
    x,perm=observed_input(v,pair);inp=torch.from_numpy(x)
    transforms=(0,2);z=network()(torch.cat([rotate(inp,t) for t in transforms]))
    normalized=[]
    for i,t in enumerate(transforms):
        a=z[i,action_map(t)]
        normalized.append(torch.stack([a[:,:3].softmax(1)[:,0],a[:,3:6].softmax(1)[:,0],
                                        a[:,6:9].softmax(1)[:,0],a[:,9].sigmoid(),a[:,10].sigmoid(),a[:,11].sigmoid()],1))
    return torch.stack(normalized).mean(0).numpy()[perm]


def options():
    return [(0,0.,0.,0.,0.)]+[(scope,mass,optimal,survive,mix)
        for scope in (0,1,2) for mass,optimal,survive,mix in [(.65,.42,.5,.65),(1.4,.8,1.1,.85),
            (2.,.3,.9,1.),(.4,1.1,1.2,.45)]]


@lru_cache(4096)
def known(memory):
    return sum(len(line)-line.count("?") for line in memory)


def scores(v,pair,params):
    final=late_scores(v,pair,1)
    if final is not None:return correction().adjust(v,pair,final,True),True
    q=early_score(v,pair);scope,mass,optimal,survive,mix=params
    if mass and max(v.fuel,v.health)<95:
        n=known(v.memory)
        if (scope==0 and n<=35) or (scope==1 and n<=75) or scope==2:
            z=estimates(v,pair);mask=q>-1.e5
            d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
            priority=-(stock-d)/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3)
            priority[d==0]=-100
            need=np.exp((priority-priority.max()).clip(-30,0));need/=need.sum()
            # Actual fuel cannot be replenished by visiting R.
            urgent=np.clip((10.-(stock[0]-d[0]))/10.,0.,1.)
            fuel=mix*need[0]+(1.-mix)*urgent
            aim=fuel*z[:,0]+(1.-fuel)*z[:,1]
            q=np.where(mask,q+mass*aim+optimal*z[:,4]+survive*z[:,3],-1.e6)
    return correction().adjust(v,pair,q,False),False
