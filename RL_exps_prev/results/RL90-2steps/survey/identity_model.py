"""A shared neural head for each individual F, R and B destination."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from directional import DirectionNet,rotate,action_map
from goal_model import HERE,WIDTH,observed_input

class IdentityNet(nn.Module):
    def __init__(self):
        super().__init__();self.body=DirectionNet()
        self.anchor=nn.Sequential(nn.Linear(48+13,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU())
        self.sign=nn.Linear(48,3)
        self.route=nn.Sequential(nn.Linear(96,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,42))
    def forward(self,x):
        batch=len(x);z=x[:,WIDTH-26:].float()-100
        action=self.body.action[:-1](self.body.tokens(x))
        anchors=z[:,:10].reshape(batch,1,5,2);px=anchors[:,:,:,0];py=anchors[:,:,:,1]
        u=self.body.u.float()[None,:,None];v=self.body.v.float()[None,:,None]
        def full(a):return a.expand(batch,8,5)
        gauge=z[:,[10,10,11,11,10]].clone();gauge[:,4]=0
        stock=torch.stack([z[:,22],z[:,22],2*z[:,23]-1,2*z[:,23]-1,torch.minimum(z[:,22],2*z[:,23]-1)],1)
        types=torch.arange(5,device=x.device)[None,None]
        extra=torch.stack([full(px/36),full(py/36),full((px.abs()+py.abs())/45),
             full(torch.maximum(px.abs(),py.abs())/35),full((px*u+py*v)/36),full((px*v-py*u).abs()/36),
             full((types<2).float()),full(((types>=2)&(types<4)).float()),full((types==4).float()),
             full(gauge[:,None]/45),full(stock[:,None]/100),full((stock-gauge)[:,None].clamp(-30,70)/50),
             full((gauge[:,None]-torch.maximum(px.abs(),py.abs())).clamp(-30,40)/30)],3)
        edge=self.anchor(torch.cat([action[:,:,None].expand(-1,-1,5,-1),extra],3))
        values=self.route(torch.cat([edge.amax(1),edge.mean(1)],2))
        return self.sign(edge),values[:,:,:36],values[:,:,36:39],values[:,:,39:]

@lru_cache(1)
def trained():
    net=IdentityNet();net.load_state_dict(torch.load(HERE/"identity.pt",map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)

@lru_cache(4096)
@torch.inference_mode()
def predictions(v,pair):
    obs,perm=observed_input(v,pair);inp=torch.from_numpy(obs);transforms=(0,2)
    sign,distance,viable,margin=trained()(torch.cat([rotate(inp,t) for t in transforms]))
    gradient=sum(sign[i,action_map(t)].softmax(2)[:,:,0] for i,t in enumerate(transforms))/len(transforms)
    distance=(distance.softmax(2)*torch.arange(36)).sum(2).mean(0)*4+1.5
    return gradient.numpy()[perm],distance.numpy(),viable.sigmoid().mean(0).numpy(),margin.mean(0).numpy()*30
