"""Predict geometry and route values on the whole public map, including distant frontiers."""
from functools import lru_cache
import os
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from policy import HERE,ROOT
from composed import correction,early_score,late_scores

SIDE=41
DX=(0,1,0,-1,1,1,-1,-1)
DY=(-1,0,1,0,-1,1,1,-1)
LOOKUP=np.zeros(256,np.uint8)
for symbol,index in (("?",0),("#",1),(".",2),("A",2),("F",3),("R",4),("B",5)):
    LOOKUP[ord(symbol)]=index


def board(grid):
    h,w=len(grid),len(grid[0])
    assert max(h,w)<=SIDE
    result=np.full((SIDE,SIDE),6,np.uint8)
    result[:h,:w]=LOOKUP[np.frombuffer("".join(grid).encode(),np.uint8).reshape(h,w)]
    return result


def features(v,pair):
    image=board(v.memory)
    x,y=v.position
    image[y+v.dy,x+v.dx]=5
    dx,dy=v.last_move.value if v.moved else (0,0)
    previous=[-2 if z is None else z-d for z,d in zip(pair,(v.fuel_distance,v.repair_distance))]
    state=[x,y,dx,dy,v.fuel_distance,v.repair_distance,v.fuel,v.health,*previous]
    return image,np.array(state,np.int16)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class Atlas(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(7,8)
        self.low=block(14,20)
        self.mid=block(20,28)
        self.top=block(28,40)
        self.context=nn.Sequential(nn.Linear(6,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,40))
        self.up=block(68,28)
        self.decode=block(48,24)
        self.fields=nn.Conv2d(24,4,1)
        self.read=nn.Sequential(nn.Linear(24+4+40+40+4,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,5))
        yy,xx=torch.meshgrid(torch.arange(SIDE),torch.arange(SIDE),indexing="ij")
        self.register_buffer("xx",xx.float())
        self.register_buffer("yy",yy.float())
        self.register_buffer("dx",torch.tensor(DX))
        self.register_buffer("dy",torch.tensor(DY))

    def forward(self,image,state):
        x,y=state[:,0].long(),state[:,1].long()
        vx=self.xx[None]-x[:,None,None]
        vy=self.yy[None]-y[:,None,None]
        px=vx+state[:,2,None,None]
        py=vy+state[:,3,None,None]
        planes=torch.stack((vx/35,vy/35,(vx==0)&(vy==0),(px==0)&(py==0),
                            (self.xx%2).expand_as(vx),(self.yy%2).expand_as(vy)),1)
        h=self.low(torch.cat([self.embedding(image.long()).permute(0,3,1,2),planes],1))
        m=self.mid(F.avg_pool2d(h,2))
        coarse=self.top(F.avg_pool2d(m,2))
        z=state[:,4:].float()/state.new_tensor([35,35,60,60,2,2]).float()
        condition=self.context(z)
        coarse=coarse+condition[:,:,None,None]
        u=self.up(torch.cat([m,F.interpolate(coarse,size=m.shape[-2:],mode="nearest")],1))
        decoded=self.decode(torch.cat([h,F.interpolate(u,size=h.shape[-2:],mode="nearest")],1))
        maps=self.fields(decoded)
        which=torch.arange(len(x),device=x.device)[:,None]
        adj=torch.cat([decoded,maps],1).permute(0,2,3,1)[which,y[:,None]+self.dy,x[:,None]+self.dx]
        shared=torch.cat([coarse.amax((2,3)),condition],1)[:,None].expand(-1,8,-1)
        orientation=torch.stack([self.dx,self.dy,self.dx.abs(),self.dy.abs()],1).float()[None].expand(len(x),-1,-1)
        return maps,self.read(torch.cat([adj,shared,orientation],2))


@lru_cache(1)
def net():
    obj=Atlas()
    obj.load_state_dict(torch.load(HERE/"global-atlas.pt",weights_only=True,map_location="cpu"))
    return obj.eval().requires_grad_(False)


@lru_cache(1)
def parent():
    sys.path.insert(0,str(ROOT/"results/RL90-2steps/wave9"))
    from first_combined import Solver
    return Solver(ROOT,False)


@lru_cache(2048)
@torch.inference_mode()
def estimate(v,pair):
    img,z=features(v,pair)
    _,edge=net()(torch.from_numpy(img[None]),torch.from_numpy(z[None]))
    return edge[0].numpy()


def options():
    return [(0.,0,0)]+[(gain,limit,method) for limit in (3,10,99) for gain,method in
                        ((.35,0),(1.1,0),(.7,1),(1.4,2))]


def scores(v,pair,config):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair)
    legal=q>-1.e5
    strength,limit,method=config
    free=(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    if not strength or legal.sum()<2 or min(free)>limit:return q,False
    e=estimate(v,pair)
    kind=int(free[1]<free[0])
    value=.7*e[:,3]+.3*e[:,4] if method==0 else (.70*e[:,4]+.30*e[:,kind] if method==1 else .55*e[:,kind]+.45*e[:,3])
    delta=(value-value[legal].max()).clip(-7,0)
    return np.where(legal,q+strength*delta,-1.e6),False
