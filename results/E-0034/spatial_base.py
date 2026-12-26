"""Shared layout features see no service readings. Only one query uses its two scalars."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F
from policy import MOVES, BlindView
from route_base import RouteEncoder, Network as Itinerary

CODES = np.array([{"?":1,"#":2,".":3,"A":3,"F":4,"R":5,"B":6}.get(chr(i),0)
                  for i in range(256)],dtype=np.uint8)


def board(memory, goal):
    h,w=len(memory),len(memory[0])
    out=CODES[np.frombuffer("".join(memory).encode("ascii"),np.uint8)].reshape(h,w)
    out[goal[1],goal[0]]=6
    return out


def image(b):
    h,w=b.shape
    yy,xx=np.mgrid[:h,:w]
    by,bx=np.argwhere(b==6)[0]
    planes=[(b==i).astype(np.float32) for i in range(1,7)]
    planes.extend(((xx-bx)/35,(yy-by)/35,np.maximum(abs(xx-bx),abs(yy-by))/35,
                   np.minimum(xx,w-1-xx)/20,np.minimum(yy,h-1-yy)/20))
    for k in (4,5):
        d=(ndimage.distance_transform_cdt(b!=k,metric="chessboard")
           if (b==k).any() else np.full((h,w),60))
        planes.append(np.minimum(2.,d/30))
    return np.stack(planes).astype(np.float32)


def sensor_features(values):
    present=(values>=0).float()
    return torch.cat((present,values.clamp(0,150)/50,torch.log1p(values.clamp(0,300))/4),-1)


class Layout(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(13,40,3,padding=1)
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.Conv2d(40,40,3,padding=d,dilation=d),nn.SiLU(),nn.Conv2d(40,40,1))
            for d in (1,2,4,8,2,1))
        self.local=nn.Conv2d(40,40,1)
        self.global_context=nn.Linear(40,16)
        self.direction=nn.Sequential(nn.Linear(62,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,24))

    def embed(self,pixels):
        mask=(pixels[:,:6].sum(1,keepdim=True)>0).float()
        y=F.silu(self.entry(pixels))*mask
        for block in self.blocks:
            y=F.silu(y+block(y))*mask
        pooled=(y*mask).sum((-2,-1))/mask.sum((-2,-1)).clamp_min(1)
        return self.local(y),F.silu(self.global_context(pooled))

    def read(self,embedding,pooled,indices,xy,readings):
        local=embedding[indices,:,xy[:,1],xy[:,0]]
        query=torch.cat((local,pooled[indices],sensor_features(readings)),-1)
        return self.direction(query).reshape(-1,3,8)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Itinerary().requires_grad_(False)
        self.layout=Layout()
        self.mix=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,2))
        nn.init.zeros_(self.mix[-1].weight);nn.init.zeros_(self.mix[-1].bias)
        self.register_buffer("strength",torch.tensor(0.))

    def forward(self,base,proposal,facts):
        modifier=self.mix(facts)
        votes=(proposal-proposal.amax(-1,keepdim=True)).clamp(-5,0)
        scale=self.strength * (1+.8*modifier[...,0].tanh())
        prior=base*(1+.35*modifier[...,1].tanh()).unsqueeze(-1)
        return prior+scale.unsqueeze(-1)*votes


class Encoder:
    def __init__(self,net,absent=False):
        self.net=net
        self.route=RouteEncoder()
        self.absent=absent
        self.embedding=lru_cache(maxsize=3)(self._embedding)
        self.encode=lru_cache(maxsize=128)(self._encode)

    @torch.no_grad()
    def _embedding(self,memory,goal):
        pixels=torch.from_numpy(image(board(memory,goal))).unsqueeze(0)
        device=next(self.net.layout.parameters()).device
        return self.net.layout.embed(pixels.to(device))

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        route,prior,_=self.route.encode(v)
        device=next(self.net.base.parameters()).device
        raw=torch.as_tensor(prior,device=device)+self.net.base.adjust(torch.as_tensor(route,device=device)).squeeze(-1)
        base=raw.amax(-1).cpu().numpy()
        a,k=np.unravel_index(int(raw.argmax()),tuple(raw.shape))
        x,y=v.position;goal=(x+v.dx,y+v.dy)
        spatial,pooled=self.embedding(v.memory,goal)
        xy=torch.tensor([[x,y]],device=device)
        readings=np.array([-1 if val is None else val for val in (v.fuel_distance,v.repair_distance)],np.float32)
        sensor=torch.as_tensor(readings,device=device).unsqueeze(0)
        if self.absent:sensor=torch.full_like(sensor,-1)
        proposal=self.net.layout.read(spatial,pooled,torch.zeros(1,device=device,dtype=torch.long),xy,sensor)[0,k].cpu().numpy()
        possible=base>-1000
        proposal=proposal.copy();proposal[~possible]=-1e4
        top=np.sort(proposal[possible])
        margin=min(5.,top[-1]-top[-2]) if len(top)>1 else 5.
        facts=np.array([k==0,k==1,k==2,margin/3,
            max(-1,min(3,readings[0]/40)),max(-1,min(3,readings[1]/40)),
            float(np.argmax(proposal)==a),possible.sum()/8],np.float32)
        return base,proposal,facts


class Policy:
    def __init__(self,net,absent=False):
        self.net=net;self.encoder=Encoder(net,absent)
    @torch.no_grad()
    def __call__(self,v):
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in self.encoder.encode(v))).argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())

