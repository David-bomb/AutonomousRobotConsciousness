"""Predict all eight distance changes with local move tokens and shared action weights."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from spatial_model import SIDE,SCALARS,SensorImage

DX=(0,1,0,-1,1,1,-1,-1)
DY=(-1,0,1,0,-1,1,1,-1)

def transform(v,t):
    x,y=v.unbind(-1)
    if t&1:x,y=y,x
    return torch.stack((-x if t&2 else x,-y if t&4 else y),-1)

def rotate(x,t):
    if not t:return x
    img=x[:,:SIDE*SIDE].reshape(-1,SIDE,SIDE)
    if t&1:img=img.transpose(1,2)
    if t&2:img=img.flip([2])
    if t&4:img=img.flip([1])
    z=x[:,SIDE*SIDE:].to(torch.int16)-100
    for a,b in [(0,10),(14,16)]:z[:,a:b]=transform(z[:,a:b].reshape(len(z),-1,2),t).reshape(len(z),-1)
    if t&1:
        for a in (16,18,20):z[:,a:a+2]=z[:,a:a+2].flip([1])
    if t&2:z[:,18]=z[:,20]-1-z[:,18]
    if t&4:z[:,19]=z[:,21]-1-z[:,19]
    return torch.cat((img.reshape(-1,SIDE*SIDE),(z+100).to(x.dtype)),1)

def action_map(t):
    moves=list(zip(DX,DY));rotated=transform(torch.tensor(moves),t).tolist()
    return [moves.index(tuple(d)) for d in rotated]

class DirectionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(8,6)
        self.encode=nn.Sequential(nn.Conv2d(12,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                                  nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.mid=nn.Sequential(nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                               nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU())
        self.far=nn.Sequential(nn.Conv2d(32,48,3,stride=2,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
                               nn.Conv2d(48,48,3,padding=2,dilation=2),nn.SiLU(),
                               nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(48*9,72),nn.SiLU())
        self.geo=nn.Sequential(nn.Linear(SCALARS,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48))
        self.action=nn.Sequential(nn.Linear(24+32+72+48+13,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,48),nn.SiLU(),nn.Linear(48,3))
        y,x=torch.meshgrid(torch.arange(SIDE)-SIDE//2,torch.arange(SIDE)-SIDE//2,indexing="ij")
        self.register_buffer("xx",x.float());self.register_buffer("yy",y.float())
        self.register_buffer("u",torch.tensor(DX));self.register_buffer("v",torch.tensor(DY))
        self.register_buffer("scales",torch.tensor([25]*10+[30,30,2,2,1,1,1,1,25,25,30,30,60,60,1,25]))
    def tokens(self,inputs):
        b=len(inputs);z=inputs[:,SIDE*SIDE:].float()-100
        pix=inputs[:,:SIDE*SIDE].reshape(b,SIDE,SIDE).long()
        xx=self.xx[None];yy=self.yy[None]
        distance=[]
        for j in range(2):
            rx=z[:,4*j:4*j+3:2,None,None]-xx
            ry=z[:,4*j+1:4*j+4:2,None,None]-yy
            distance.append((rx.abs()+ry.abs()).amin(1)/32)
        planes=torch.stack([*distance,((xx+z[:,16,None,None])%2).expand(-1,SIDE,SIDE),
                            ((yy+z[:,17,None,None])%2).expand(-1,SIDE,SIDE),
                            xx.expand(b,-1,-1)/12,yy.expand(b,-1,-1)/12],1)
        h=self.encode(torch.cat([self.emb(pix).permute(0,3,1,2),planes],1))
        m=self.mid(h);context=torch.cat([self.far(m),self.geo(z/self.scales)],1)[:,None].expand(-1,8,-1)
        near=h[:,:,12+self.v,12+self.u].transpose(1,2)
        far=m[:,:,6+self.v,6+self.u].transpose(1,2)
        # For every candidate, retain its longitudinal and transverse relation to the five destinations.
        pts=z[:,:10].reshape(b,1,5,2)
        u=self.u.float()[None,:,None];v=self.v.float()[None,:,None]
        axis=torch.cat([(pts[:,:,:,0]*u+pts[:,:,:,1]*v)/28,
                        (pts[:,:,:,0]*v-pts[:,:,:,1]*u).abs()/28,
                        (u*v).abs().expand(b,-1,-1),u.expand(b,-1,-1),v.expand(b,-1,-1)],2)
        return torch.cat([near,far,context,axis],2)
    def forward(self,inputs):
        return self.action(self.tokens(inputs))

class Orbit(nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net
    def forward(self,x):
        views=(0,2,4,7)
        logits=self.net(torch.cat([rotate(x,t) for t in views],0)).chunk(len(views))
        return torch.stack([z[:,action_map(t)].log_softmax(2) for t,z in zip(views,logits)]).mean(0)

class DirectionImage(SensorImage):
    def __init__(self,path):
        net=DirectionNet();net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.net=Orbit(net).eval().requires_grad_(False)
