"""A first physical command with an observation-contingent second decision."""
from ctypes import CDLL, c_void_p, c_int
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from policy import MOVES, BlindView
from direction_base import Policy as Geometry, PhysicalNet
from proposals import RoadNet, encode, generate
from metric_panel import search, equalities

lib = CDLL(str(Path(__file__).with_name("tree.dll")))
lib.tree62.argtypes = [c_void_p]*2+[c_int]*5+[c_void_p,c_int]+[c_void_p]*5
lib.tree62.restype = None
RESERVES = np.array([(f,h,p) for f,h in ((10,30),(30,6),(26,16),(70,45)) for p in (0,1)],np.int32)

def evaluate_worlds(boards, kinds, pos, goal, reserves):
    maps=np.ascontiguousarray(boards,np.uint8)
    kind=np.ascontiguousarray(kinds,np.uint8)
    rr=np.ascontiguousarray(reserves,np.int32)
    nw,h,w=maps.shape
    nr=len(rr)
    values=np.empty((nw,nr,8,8),np.float32)
    first=np.empty((nw,nr,8),np.float32)
    keys=np.empty((nw,8,3),np.int32)
    terminal=np.empty((nw,nr,8),np.int32)
    dest=np.empty((nw,8),np.int32)
    lib.tree62(maps.ctypes.data,kind.ctypes.data,nw,w,h,pos,goal,rr.ctypes.data,nr,
               *(z.ctypes.data for z in (values,first,keys,terminal,dest)))
    return SimpleNamespace(u=values,first=first,keys=keys,terminal=terminal,dest=dest)

def reductions(tree):
    nw,nr=tree.u.shape[:2]
    base=tree.u.mean(axis=(0,1),dtype=np.float64).max(-1)
    conditional=np.zeros(8,np.float64)
    group_sizes=[]
    for a in range(8):
        _,ids=np.unique(tree.keys[:,a],axis=0,return_inverse=True)
        counts=np.bincount(ids)
        group_sizes.append(counts.tolist())
        for i in range(len(counts)):
            # An absorbed scenario has the same value for every continuation.
            conditional[a]+=tree.u[ids==i,:,a].sum(axis=(0,1),dtype=np.float64).max()/(nw*nr)
    return base,conditional,group_sizes

def root(v,net,target):
    pub=encode(v)
    s=search(v,pub,generate(net.generator,pub),target,keep=True)
    ids=np.flatnonzero(equalities(v,s).all(1))
    if not len(ids):return None
    ids=ids[np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)]
    boards=s.boards[ids]
    h,w=pub.shape[1:];x,y=v.position
    res=RESERVES.copy()
    if v.moved:
        if v.window[1][1]=="F":res[:,0]=100
        if v.window[1][1]=="R":res[:,1]=100
    kinds=pub[3]+2*pub[4]
    data=evaluate_worlds(boards,kinds,y*w+x,(y+v.dy)*w+x+v.dx,res)
    return data

def channels(opened,mode_value,legal,covered):
    best=legal if legal.any() else np.ones(8,bool)
    columns=[opened,4*(opened-opened[best].max()),mode_value,
             4*(mode_value-mode_value[best].max()),4*(mode_value-opened),np.full(8,float(covered))]
    return np.clip(np.stack(columns,axis=-1),-5,5).astype(np.float32)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.legacy=PhysicalNet().requires_grad_(False)
        self.generator=RoadNet().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(64,96),nn.ReLU(),nn.Linear(96,48),nn.ReLU(),nn.Linear(48,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("gain",torch.tensor(1.0))
    def forward(self,x,b):
        return b+.5*x[...,61]+self.gain*4*torch.tanh(self.head(x).squeeze(-1))

class Policy:
    def __init__(self,net,mode="contingent"):
        if mode not in ("contingent","open"):raise ValueError("Unsupported plan")
        self.net=net;self.geometry=Geometry(net.legacy);self.mode=mode
    def inputs(self,v,details=False):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,b,_,t=self.geometry.inputs(v)
        tree=root(v,self.net,t)
        if tree is None:opened=conditional=np.zeros(8);groups=[]
        else:opened,conditional,groups=reductions(tree)
        chosen=conditional if self.mode=="contingent" else opened
        f=channels(opened,chosen,b>-999,tree is not None)
        z=np.concatenate((x,f),axis=1)
        if details:return z,b,tree,opened,conditional,groups
        return z,b,(tree is not None)
    @torch.inference_mode()
    def __call__(self,v):
        z,b,_=self.inputs(v)
        return MOVES[self.net(torch.from_numpy(z),torch.from_numpy(b)).argmax().item()]

def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return lru_cache(maxsize=256)(Policy(net.eval()))
