"""Correct G05 only after a proof about the measured nearest service."""
import ctypes
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
G=ROOT/"results/E-0021/conditional"
BASE=G/"runs/dagger-frozen.pt"
sys.path[:0]=[str(G/"guarded"),str(ROOT/"results/E-0018"),str(ROOT)]
spec=importlib.util.spec_from_file_location("e33_guarded",G/"guarded/policy_impl.py")
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
from policy import BlindView,MOVES,OFFSETS

dll=ctypes.CDLL(str(HERE/"cert.dll"))
native=dll.certificate
integer=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
native.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*10+[integer]*3
native.restype=None

@lru_cache(maxsize=1)
def frozen():
    if hashlib.sha256(BASE.read_bytes()).hexdigest()!="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980":
        raise RuntimeError("G05 hash")
    return guard.load_policy(BASE).net.eval()

def certificate(view,target):
    if type(view) is not BlindView:raise TypeError("expected BlindView")
    x,y=view.position;w=len(view.memory[0])
    out=np.zeros((8,2,4),np.int32);address=np.zeros((8,2),np.int32);possible=np.zeros(2,np.int32)
    native("".join(view.memory).encode("ascii"),w,len(view.memory),x,y,x+view.dx,y+view.dy,target%w,target//w,
           *(-1 if d is None else d for d in (view.fuel_distance,view.repair_distance)),out,address,possible)
    return out,address,possible

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(14,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return self.net(x).squeeze(-1)+x[...,0]-.5

class Policy:
    def __init__(self,head,mode="full"):
        self.head=head.eval();self.mode=mode
        self.base=guard.GuardedPolicy(frozen())
        self.inputs=lru_cache(maxsize=80)(self._inputs)
        self.decision=lru_cache(maxsize=80)(self._decision)

    @torch.inference_mode()
    def _inputs(self,view):
        if type(view) is not BlindView:raise TypeError("expected BlindView")
        x,base,_,target=self.base.inputs(view)
        logits=self.base.net(torch.from_numpy(x),torch.from_numpy(base)).numpy()
        old=int(logits.argmax())
        w=len(view.memory[0]);tx,ty=target%w,target//w
        pos=view.position;goal=(pos[0]+view.dx,pos[1]+view.dy)
        kind=view.memory[ty][tx]
        if (tx,ty)==goal or kind not in ("F","R"):return old,target,None
        k=int(kind=="R")
        r=(view.fuel_distance,view.repair_distance)[k]
        if r is None or r<=0:return old,target,None
        bounds,addr,count=certificate(view,target)
        l,u,status,_=bounds[:,k,:].T
        if status[old]!=-1 or int(addr[:,0].min())>r:return old,target,None
        can=(status!=-1)&(addr[:,0]<=r)
        if not can.any():return old,target,None
        cand=np.flatnonzero(can)
        # Lexicographic preference; the first Move wins a residual tie.
        best=max(cand,key=lambda i:(addr[i,1]==r,u[i]==r,status[i],-addr[i,0],logits[i],-i))
        certain=bool(count[k]==1 or addr[:,1].min()==r)
        dtx,dty=tx-pos[0],ty-pos[1]
        other=(view.fuel_distance,view.repair_distance)[1-k]
        features=np.array([certain,k,count[k]/5,min(r/30,2),min(2,r/max(1,max(abs(dtx),abs(dty)))),
              int(addr[best,1]==r),int(u[best]==r),status[best]==1,int(l[old]>r),min(2,max(0,int(l[old])-r)/5),
              min(2,abs(float(logits[best]-logits[old]))/4),len(cand)/8,
              min(2,(other if other is not None else -1)/30),x[best,38]],np.float32)
        return old,target,(int(best),features,k,r,int(status[best]),certain)

    @torch.inference_mode()
    def _decision(self,view):
        old,_,data=self.inputs(view)
        if data is None or self.mode=="off":return old
        alt,feat,*_=data
        if self.mode=="always":return alt
        return alt if float(self.head(torch.from_numpy(feat)))>0 else old

    def __call__(self,view):
        return MOVES[self.decision(view)]

def load_policy(weights_path):
    torch.set_num_threads(1)
    head=Head();head.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(head)
