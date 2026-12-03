from functools import lru_cache
import numpy as np
import torch
from torch import nn
from policy import BlindView
K=8
PUBLIC=8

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
    # Numerical sensor values are excluded from map proposals in every arm.
    return f


@lru_cache(maxsize=96)
def panel_noise(h,w):
    # A separate fixed sequence for each row keeps shared coordinates invariant to panel dimensions.
    def field(seed,idx):
        return np.stack([np.random.default_rng([seed,idx,y]).random(w) for y in range(h)])
    noises=np.array([[field(56020,step*K+k) for k in range(K)] for step in range(4)],np.float32)
    perms=np.argsort(np.stack([field(56021,k) for k in range(K)]),axis=0)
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


