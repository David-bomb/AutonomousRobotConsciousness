"""Physical control from jointly verified metric witnesses in the current BlindView."""
import ctypes
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from policy import MOVES,OFFSETS,BlindView
from direction_base import PhysicalNet
from guard_base import GuardedPolicy
from proposals import RoadNet,encode,generate

N_PANEL=20
NO,YES,UNKNOWN=0,1,2
DLL=ctypes.CDLL(str(Path(__file__).with_name("solver.dll")))
PTR=ctypes.c_void_p
DLL.solve56.argtypes=[PTR]*3+[ctypes.c_int]*13+[PTR]*5
DLL.solve56.restype=ctypes.c_int


@dataclass
class SearchResult:
    distances:np.ndarray
    masks:np.ndarray
    rawids:np.ndarray
    stats:np.ndarray
    boards:np.ndarray|None


def search(v,pub,maps,target,*,extra=-1,neighbor=-1,wanted=-1,anchors=4,budget=8,keep=False):
    h,w=pub.shape[1:];x,y=v.position;pos=y*w+x;goal=(y+v.dy)*w+x+v.dx
    hard=np.ascontiguousarray(np.where(pub[0]==0,0,np.where(pub[1]>0,1,2)),np.uint8)
    kind=np.ascontiguousarray(pub[3]+2*pub[4],np.uint8)
    roads=np.ascontiguousarray(maps,np.uint8)
    if roads.shape!=(8,h,w) or not 1<=anchors<=4 or budget<0:raise ValueError("Invalid proposal panel or search budget")
    if extra!=-1:
        if extra not in (1,2) or not 0<=neighbor<h*w:
            raise ValueError("Unavailable first move")
        dx,dy=neighbor%w-x,neighbor//w-y
        if (dx,dy) not in [m.value for m in MOVES] or "#" in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]):
            raise ValueError("Unavailable first move")
    cap=8+4*anchors*budget
    dist=np.empty((cap,5),np.int32);masks=np.empty((cap,4),np.uint8)
    rawids=np.empty(8,np.int32);stats=np.empty(10,np.int32)
    worlds=np.empty((cap,h,w),np.uint8) if keep else None
    rf=-1 if v.fuel_distance is None else v.fuel_distance
    rr=-1 if v.repair_distance is None else v.repair_distance
    n=DLL.solve56(hard.ctypes.data,kind.ctypes.data,roads.ctypes.data,w,h,pos,goal,target,rf,rr,
        extra,neighbor,wanted,anchors,budget,cap,dist.ctypes.data,masks.ctypes.data,rawids.ctypes.data,
        worlds.ctypes.data if keep else None,stats.ctypes.data)
    if n<1 or n>cap:raise RuntimeError("Search pool exceeded registered bound")
    return SearchResult(dist[:n],masks[:n],rawids,stats,None if worlds is None else worlds[:n])


def equalities(v,s):
    readings=np.asarray([-1 if val is None else val for val in (v.fuel_distance,v.repair_distance)])
    return s.distances[:,1:3]==readings


def distributions(v,s,mode):
    eq=equalities(v,s);both=eq.all(1)
    raw=np.zeros(len(both),bool);raw[s.rawids]=True
    def normal(m):
        chosen=m if m.any() else raw
        return chosen.astype(np.float32)/chosen.sum()
    if mode=="separate":
        f,r=normal(eq[:,0]),normal(eq[:,1])
        return np.stack([.5*(f+r),f,r,.5*(f+r)])
    if mode=="joint":mass=normal(both)
    elif mode=="masked":mass=normal(np.ones(len(raw),bool) if both.any() else raw)
    elif mode=="raw":mass=normal(raw)
    else:raise ValueError(mode)
    return np.broadcast_to(mass,(4,len(raw)))


def panel_features(v,s,mode):
    weights=distributions(v,s,mode)
    moves=(s.masks[...,None] & (1<<np.arange(8)))!=0
    votes=np.einsum("gn,nga->ga",weights,moves/np.maximum(1,moves.sum(-1,keepdims=True)))
    support=weights.T>0
    common=(moves | ~support[...,None]).all(0)
    d=s.distances[:,:4]
    reach=np.einsum("gn,ng->g",weights,d>=0)
    meanlen=np.einsum("gn,ng->g",weights,np.where(d>=0,np.minimum(d,100)/50,2))
    conditional=votes/np.maximum(1e-8,votes.sum(-1,keepdims=True))
    entropy=-(conditional*np.log(np.maximum(conditional,1e-8))).sum(-1)/np.log(8.)
    z=np.concatenate((votes.T,common.T,np.broadcast_to(np.r_[reach,meanlen,entropy],(8,12))),axis=-1)
    return z.astype(np.float32),votes,common


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.legacy=PhysicalNet()
        self.generator=RoadNet()
        self.head=nn.Sequential(nn.Linear(58+N_PANEL,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("gain",torch.tensor(0.))

    def forward(self,x,b,f):
        return self.legacy(x,b)+self.gain*3*torch.tanh(self.head(torch.cat((x,f),-1)).squeeze(-1))


class Policy:
    def __init__(self,net,mode="joint"):
        self.net=net;self.guard=GuardedPolicy(net.legacy);self.mode=mode

    def inputs(self,v):
        x,b,_,t=self.guard.inputs(v)
        if float(self.net.gain)==0:
            return (x,b,np.zeros((8,N_PANEL),np.float32)),None
        pub=encode(v);maps=generate(self.net.generator,pub)
        result=search(v,pub,maps,t)
        if result.stats[3]==NO:raise AssertionError("Native view was declared globally inconsistent")
        f,_,_=panel_features(v,result,self.mode)
        both=equalities(v,result).all(1);raw=bool(both[result.rawids].any())
        return (x,b,f),(int(both.sum()),raw,int(result.stats[1]),int(result.stats[6]))

    @torch.inference_mode()
    def __call__(self,v):
        z,_=self.inputs(v)
        return MOVES[self.net(*(torch.from_numpy(a) for a in z)).argmax().item()]


def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
