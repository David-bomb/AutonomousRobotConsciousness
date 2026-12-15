"""A joint conditional road model operating on one public BlindView."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from policy import BlindView, MOVES
from direction_base import PhysicalNet
from guard_base import GuardedPolicy

K=8
PUBLIC=8
PANEL_FEATURES=17
DLL=ctypes.CDLL(str(Path(__file__).with_name("roads.dll")))
ptr=ctypes.c_void_p
DLL.query.argtypes=[ptr,ptr,*([ctypes.c_int]*6),ptr,ptr]
DLL.query.restype=None


def encode(v):
    if type(v) is not BlindView:
        raise TypeError("expected BlindView")
    h,w=len(v.memory),len(v.memory[0])
    c=np.frombuffer("".join(v.memory).encode("ascii"),np.uint8).reshape(h,w)
    x,y=v.position
    goal=(y+v.dy)*w+x+v.dx
    f=np.zeros((PUBLIC+2,h,w),np.float32)
    f[0]=c!=ord("?")
    f[1]=(c!=ord("#")) & (f[0]>0)
    f[0].flat[goal]=f[1].flat[goal]=f[2].flat[goal]=1.
    f[3]=c==ord("F")
    f[4]=c==ord("R")
    f[5,y,x]=1
    f[6:8]=np.array([min(96,t)/48 if t is not None else -1 for t in (v.fuel_distance,v.repair_distance)])[:,None,None]
    return f


@lru_cache(maxsize=96)
def panel_noise(h,w):
    # A separate fixed sequence for each row keeps shared coordinates invariant to panel dimensions.
    def field(seed,idx):
        return np.stack([np.random.default_rng([seed,idx,y]).random(w) for y in range(h)])
    noises=np.array([[field(44020,step*K+k) for k in range(K)] for step in range(4)],np.float32)
    perms=np.argsort(np.stack([field(44021,k) for k in range(K)]),axis=0)
    yy,xx=np.indices((h,w))
    cls=2*(yy%2)+(xx%2)
    return noises,perms,cls


class RoadNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=PUBLIC+2
        for dilation in (1,2,4,1):
            layers.extend((nn.Conv2d(channels,16,3,padding=dilation,dilation=dilation),nn.ReLU()))
            channels=16
        self.layers=nn.Sequential(*layers,nn.Conv2d(16,1,1))

    def forward(self,x,canvas=None):
        if canvas is None:
            return self.layers(x).squeeze(1)
        # Erase activations outside each real image between convolutions in padded training batches.
        for layer in self.layers:
            x=layer(x)
            if isinstance(layer,nn.ReLU):
                x=x*canvas
        return x.squeeze(1)


@torch.inference_mode()
def generate(net,f):
    unknown=f[0]==0
    known=f[1].astype(bool)
    u,perm,cls=panel_noise(*unknown.shape)
    tokens=np.broadcast_to(f,(K,*f.shape)).copy()
    particles=np.broadcast_to(known,(K,*known.shape)).copy()
    offset=np.arange(K)[:,None,None]
    for step in range(4):
        p=net(torch.from_numpy(tokens)).sigmoid().numpy()
        select=unknown & (cls==(step+offset)%4)
        sampled=u[step]<p
        particles[select]=sampled[select]
        tokens[:,8]+=select & sampled
        tokens[:,9]+=select & ~sampled
    return particles


def panel_kind(particles,mode):
    if mode=="joint":
        return particles
    if mode=="independent":
        return np.take_along_axis(particles,panel_noise(*particles.shape[1:])[1],axis=0)
    if mode=="single":
        return (particles.mean(0)>=.5)[None]
    raise ValueError(mode)


def queries(v,target,f,maps):
    h,w=maps.shape[1:]
    x,y=v.position
    goal=(y+v.dy)*w+x+v.dx
    roads=np.ascontiguousarray(maps,np.uint8)
    kind=np.ascontiguousarray(f[3]+2*f[4],np.int32)
    distances=np.empty((len(maps),4),np.int32)
    bits=np.empty_like(distances,dtype=np.uint8)
    DLL.query(roads.ctypes.data,kind.ctypes.data,h,w,len(maps),y*w+x,target,goal,
              distances.ctypes.data,bits.ctypes.data)
    moves=(bits[...,None] & (1<<np.arange(8)))!=0
    return distances,moves


def panel_features(v,distances,moves):
    readings=np.asarray([-1 if val is None else val for val in (v.fuel_distance,v.repair_distance)])
    delta=np.abs(distances[:,1:3]-readings)
    error=np.where((distances[:,1:3]<0)!=(readings<0),12,np.minimum(delta,12))
    joint=(error==0).all(1)
    weights=joint.astype(float) if joint.any() else np.exp(-.5*error.sum(1))
    weights/=weights.sum()
    votes=moves/np.maximum(1,moves.sum(-1,keepdims=True))
    aggregate=np.einsum("k,kga->ga",weights,votes)
    valid=distances>=0
    reach=weights @ valid
    lens=weights @ np.where(valid,np.minimum(distances,96)/48,2.)
    features=np.concatenate([aggregate.T,votes.mean(0).T,np.broadcast_to(np.r_[reach,lens,joint.mean()],(8,9))],1)
    return features.astype(np.float32),aggregate


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.legacy=PhysicalNet()
        self.generator=RoadNet()
        self.head=nn.Sequential(nn.Linear(58+PANEL_FEATURES,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("gain",torch.tensor(0.))

    def forward(self,x,base,f):
        raw=self.head(torch.cat((x,f),-1)).squeeze(-1)
        return self.legacy(x,base)+self.gain*2*torch.tanh(raw)


class Policy:
    def __init__(self,net,mode="joint"):
        self.net=net
        self.guard=GuardedPolicy(net.legacy)
        self.mode=mode

    def inputs(self,v):
        x,b,_,t=self.guard.inputs(v)
        if float(self.net.gain)==0 or (b>-999).sum()<=1:
            feat=np.zeros((8,PANEL_FEATURES),np.float32)
        else:
            pub=encode(v)
            dist,moves=queries(v,t,pub,panel_kind(generate(self.net.generator,pub),self.mode))
            feat,_=panel_features(v,dist,moves)
        return x,b,feat

    @torch.inference_mode()
    def __call__(self,v):
        return MOVES[self.net(*(torch.from_numpy(a) for a in self.inputs(v))).argmax().item()]


def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
