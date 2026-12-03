"""Learned point-to-point geodesics on a current BlindView, plus a monotone action policy."""
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from maze.interface import Move

MOVES=tuple(Move)
OFFSETS=tuple(m.value for m in MOVES)
assert OFFSETS==((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
NATIVE=ctypes.CDLL(str(HERE/"learned.dll"))
F=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
M=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
NATIVE.lf_points.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*8+[I,I,M,F,F]
NATIVE.lf_points.restype=ctypes.c_int
NATIVE.lf_pairs.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,I,ctypes.c_int,I,ctypes.c_int,F]
NATIVE.lf_pairs.restype=None


def geometry(memory,pos,goal,last=-1,moved=0,f=-1,r=-1):
    h,w=len(memory),len(memory[0])
    encoded="".join(memory).encode("ascii")
    chars=np.frombuffer(encoded,np.uint8)
    fuel=np.flatnonzero(chars==ord("F"));repair=np.flatnonzero(chars==ord("R"))
    targets=np.asarray([goal,*fuel,*repair],dtype=np.int32)
    kinds=np.repeat([0,1,2],[1,len(fuel),len(repair)])
    points=np.empty(w*h,np.int32)
    prefix=np.full((9,w*h),10**8,np.int32)
    mask=np.zeros(8,np.uint8);need=np.zeros(2,np.float32);aux=np.zeros((8,7),np.float32)
    n=NATIVE.lf_points(encoded,w,h,pos,goal,last,moved,f,r,points,prefix,mask,need,aux)
    front=points[:n]
    sources=np.r_[front,targets].astype(np.int32)
    x=np.empty((len(sources),len(targets),84),np.float32)
    NATIVE.lf_pairs(encoded,w,h,sources,len(sources),targets,len(targets),x)
    if not mask.any():mask[0]=1
    return front,targets,kinds,prefix,mask.astype(bool),need,aux,x


class Distance(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(81,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        scale=self.net(x[...,3:]).squeeze(-1).clamp(-2,3).exp()
        raw=(1+x[...,1])*scale-1
        return torch.minimum(x[...,2],torch.maximum(x[...,0],raw))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.route=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,1))
        self.physical=nn.Sequential(nn.Linear(7,12),nn.Tanh(),nn.Linear(12,1))
        for net in (self.route,self.physical):
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)

    def bias(self,t):
        return 6*self.route(t).squeeze(-1).tanh()

    def scores(self,bias,a,mask):
        h=(a[...,:3]+bias.unsqueeze(-2)).amin(-1)
        loc=a[...,3:]
        tie=.55*loc[...,0]-.4*loc[...,1]+.06*loc[...,2]-.5*(loc[...,3]+loc[...,4])+.1*(loc[...,5]+loc[...,6])
        secondary=.9*(tie+self.physical(loc).squeeze(-1)).tanh()
        return (-3*(h-h.amin(-1,keepdim=True))+secondary).masked_fill(~mask,-1e6),h

    def forward(self,t,a,mask):
        return self.scores(self.bias(t),a,mask)[0]


class Encoder:
    def __init__(self,distance):
        self.distance=distance.eval()

    @torch.inference_mode()
    def extract(self,view):
        x,y=view.position;w=len(view.memory[0])
        b=(y+view.dy)*w+x+view.dx
        front,targets,kinds,prefix,mask,need,aux,pairs=geometry(view.memory,y*w+x,b,
            -1 if view.last_move is None else OFFSETS.index(view.last_move.value),int(view.moved is True),
            -1 if view.fuel_distance is None else view.fuel_distance,-1 if view.repair_distance is None else view.repair_distance)
        n=len(front)
        d=self.distance(torch.from_numpy(pairs)).numpy()
        anchor=(d[n:]+d[n:].T)/2
        t=np.zeros((3,8),np.float32)
        t[:,:3]=np.eye(3);t[:,3:5]=need;t[:,5:7]=np.log1p([(kinds==1).sum(),(kinds==2).sum()])/3
        t[:,7]=pairs[0,0,9]
        h=np.full((9,3),1e5,np.float32)
        if n:
            v=np.full((n,3),1e5,np.float32);v[:,0]=d[:n,0]
            for k in (1,2):
                group=np.flatnonzero(kinds==k);other=np.flatnonzero(kinds==3-k)
                if not len(group):continue
                remain=anchor[group,0].copy()
                if len(other):
                    lengths=anchor[np.ix_(group,other)]+anchor[other,0][None,:]/(1+need[2-k])
                    remain=np.minimum(remain,lengths.min(1))
                v[:,k]=(d[:n,group]+remain[None,:]*(1+need[2-k])/(1+need.sum())).min(1)
            v-=1.28*pairs[:n,0,16,None]
            v=np.maximum(v,.01)
            v[front==b,0]=0
            h=(np.minimum(prefix[:,front],10000)[:,:,None]+v[None,:,:]).min(1).astype(np.float32)
        return t,np.column_stack((h[1:],aux)),mask,h[0],n

    def __call__(self,view):
        return self.extract(view)[:3]


class Frozen:
    __slots__=("net","encoder")
    def __init__(self,net,distance):
        self.net=net.eval();self.encoder=Encoder(distance)

    @torch.inference_mode()
    def inspect(self,view):
        t,a,mask,cur,n=self.encoder.extract(view)
        bias=self.net.bias(torch.from_numpy(t))
        logits,h=self.net.scores(bias,torch.from_numpy(a),torch.from_numpy(mask))
        i=int(logits.argmax())
        return MOVES[i],float((torch.from_numpy(cur)+bias).min()),float(h[i]),n

    @torch.inference_mode()
    def __call__(self,view):
        return MOVES[int(self.net(*(torch.from_numpy(x) for x in self.encoder(view))).argmax())]

def features(view,distance):
    return Encoder(distance)(view)


def load_policy(weights_path):
    s=torch.load(weights_path,map_location="cpu",weights_only=True)
    net=Actor();geo=Distance()
    net.load_state_dict(s["actor"]);geo.load_state_dict(s["distance"])
    return Frozen(net,geo)
