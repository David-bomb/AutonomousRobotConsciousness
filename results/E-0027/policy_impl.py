"""Frozen BlindView policy for patch families. Action features depend only on this view."""
import ctypes
import functools
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
H11=ROOT/"results/E-0021/gating/runs/H11-r1/tau-90.pt"
H_SHA="05b2c8d2fd6ebf51b390eb74c21ffdbc4bd4584b4969ece4865cdc41a5485194"

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

gate=module("room_h11",ROOT/"results/E-0021/gating/policy_impl.py")
route=module("room_itinerary",ROOT/"results/E-0021/conditional/route_base.py")
MOVES,BlindView=gate.MOVES,gate.BlindView
native=ctypes.CDLL(str(HERE/"rooms.dll")).rooms
native.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*10+[ctypes.c_float,
                    np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")]
native.restype=None
GRAPH=5
DIM=19

@functools.lru_cache(maxsize=1)
def frozen_base():
    if hashlib.sha256(H11.read_bytes()).hexdigest()!=H_SHA:
        raise ValueError("H11 hash")
    return gate.load_policy(H11).model.eval()

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,b,mask):
        return (b+self.net(x).squeeze(-1)).masked_fill(~mask,-1e4)

class Policy:
    def __init__(self,head,ablate=False):
        self.base=gate.Policy(frozen_base())
        self.route=route.RouteEncoder()
        self.head=head.eval()
        self.ablate=ablate
        self.inputs=functools.lru_cache(maxsize=96)(self._inputs)
        self.decision=functools.lru_cache(maxsize=96)(self._decision)

    @torch.inference_mode()
    def _inputs(self,view):
        probs=self.base.probs(view)
        patch=float(probs[2]+probs[5])
        if patch<.65 or probs.argmax() not in (2,5):
            return MOVES.index(self.base(view)),None
        raw,prior,ids=self.route.encode(view)
        scores=(torch.from_numpy(prior)+self.base.model.expert.base.adjust(torch.from_numpy(raw)).squeeze(-1)).numpy()
        old,kind=np.unravel_index(scores.argmax(),scores.shape)
        x,y=view.position
        w=len(view.memory[0])
        bx,by=x+view.dx,y+view.dy
        sites=self.route.geometry(view.memory,by*w+bx)[2]
        target=int(sites[ids[old,kind]]);tx,ty=target%w,target//w
        fields=np.zeros((8,5),np.float32)
        observed="".join(view.memory).encode("ascii")
        readings=[-1 if r is None else r for r in (view.fuel_distance,view.repair_distance)]
        native(observed,w,len(view.memory),x,y,bx,by,tx,ty,*readings,float(probs[5])/patch,fields)
        coords=route.OFFSETS + np.array([x,y])
        delta=np.array([tx-x,ty-y])
        legal=prior[:,kind]>-9000.
        mask=legal & ((raw[:,kind,13]>0)|((fields[:,0]>=.85)&(fields[:,2]>0)&(fields[:,2]<=8)))
        mask[old]=True
        baseline=np.maximum(-4,scores[:,kind]-scores[old,kind]).astype(np.float32)
        feat=np.zeros((8,DIM),np.float32)
        feat[:,:5]=fields
        feat[:,2]=np.minimum(2,feat[:,2]/30)
        feat[:,3]=np.minimum(2,feat[:,3]/8)
        feat[:,5]=baseline/4
        feat[:,6:9]=raw[:,kind,:][:,[12,13,14]]
        feat[:,9]=patch
        feat[:,10]=probs[5]/patch
        feat[:,11:14]=np.eye(3)[kind]
        feat[:,14]=(np.abs(delta).max()-np.abs(coords-[tx,ty]).max(axis=1))
        feat[:,15]=route.OFFSETS@delta/max(1,np.abs(delta).sum())
        feat[:,16]=1-observed.count(b"?")/len(observed)
        feat[:,17]=np.minimum(2,max(-1,readings[0])/30)
        feat[:,18]=np.minimum(2,max(-1,readings[1])/30)
        if self.ablate:feat[:,:GRAPH]=0
        return int(old),(feat,baseline,mask,target,int(kind))

    @torch.inference_mode()
    def _decision(self,view):
        old,data=self.inputs(view)
        if data is None:return old
        return int(self.head(*(torch.from_numpy(a) for a in data[:3])).argmax())

    def __call__(self,view):
        return MOVES[self.decision(view)]

def load_policy(weights_path):
    torch.set_num_threads(1)
    head=Head()
    head.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(head)
