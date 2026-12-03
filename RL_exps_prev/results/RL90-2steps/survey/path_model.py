"""Trainable eight-action correction using observed distances and a train-only path dictionary."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
import torch
from torch import nn
from policy import HERE, MOVES, base, prior

native="posterior.dll" if os.environ.get("RL90_POSTERIOR")=="1" else (
    "joint_paths.dll" if os.environ.get("RL90_COUPLED")=="1" else "paths.dll")
lib=ct.CDLL(str(HERE/native))
integer=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
lib.read_paths.argtypes=[ct.c_char_p]
lib.path_votes.argtypes=[ct.c_char_p,*([ct.c_int]*4),integer,integer,integer,np.ctypeslib.ndpointer(np.float64)]
lib.path_votes.restype=None

@lru_cache(1)
def dictionary():
    groups=lib.read_paths(os.fsencode(HERE/"paths.bin"))
    if groups<=0: raise RuntimeError("Missing path dictionary")
    return groups

@lru_cache(6000)
def data(v,pair):
    dictionary()
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    obs=np.array([v.fuel_distance,v.repair_distance],dtype=np.int32)
    old=np.array([-1 if k is None else k for k in pair],dtype=np.int32)
    stocks=np.array([v.fuel,2*v.health-1])
    delta=np.where(old<0,0,obs-old)
    ids=prior.sites(v.memory,(x+v.dx,y+v.dy))[1:].copy()
    raw=np.empty((8,2,8))
    lib.path_votes("".join(v.memory).encode("ascii"),w,len(v.memory),p,p-dy*w-dx,ids,obs,old,raw)
    archive=base()
    q,legal,gradient,parts=prior.base_parts(archive.early,v,pair)
    action=int(q.argmax())
    _,alt,margin=archive.decision(v,pair)
    if margin>archive.threshold: action=alt
    previous=np.array([m.value==(-dx,-dy) for m in MOVES])[:,None]
    evidence=prior.evidence(v,pair)
    rows=[(raw/(raw.max(0,keepdims=True)+1e-8)).reshape(8,-1),
          (np.log1p(raw)/12).reshape(8,-1),
          (evidence/(evidence.max(0,keepdims=True)+1e-8)).reshape(8,-1),
          gradient.reshape(8,-1),np.tanh(parts/5),np.eye(8)[:,action,None],
          np.clip((q-q[legal].max())/max(.7,q[legal].std()),-7,0)[:,None],previous]
    global_input=np.r_[stocks/100,obs/50,np.clip((stocks-obs)/6,-4,4),delta,old>=0,
                       legal.sum()/8,abs(v.dx)/30,abs(v.dy)/30]
    rows.append(np.tile(global_input,(8,1)))
    feat=np.concatenate(rows,axis=1).astype(np.float32)
    feat[~legal]=0
    return feat,legal,action

class Rank(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(n,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,8))
    def forward(self,x,m):
        h=self.embed(x)
        ctx=h.masked_fill(~m[:,:,None],-1e4).amax(1,keepdim=True)
        return self.read(torch.cat([h,ctx.expand_as(h)],-1))

class PathHead:
    def __init__(self,path):
        pack=torch.load(path,map_location="cpu",weights_only=True)
        self.net=Rank(pack["n"])
        self.net.load_state_dict(pack["state"]);self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def estimate(self,v,pair):
        x,m,own=data(v,pair)
        z=self.net(torch.from_numpy(x[None]),torch.from_numpy(m[None]))[0]
        # Outputs include full-route viability, optimal expert action and both gradient distributions.
        return m,own,z[:,0].sigmoid().numpy(),z[:,1].numpy(),z[:,2:].reshape(8,2,3).softmax(2)[:,:,0].numpy()
