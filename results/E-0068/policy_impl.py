"""An autonomous eight-move actor recomputed from one immutable public observation."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("e68_e42_public",ROOT/"results/E-0042/policy_impl.py")
public=importlib.util.module_from_spec(spec);spec.loader.exec_module(public)
sys.path.insert(0,str(HERE))
from history68 import infer
BlindView,MOVES,OFFSETS=public.BlindView,public.MOVES,public.OFFSETS
G=public.G;GWEIGHTS=public.GWEIGHTS
WIDTH=80


def mixture(r,arm):
    key,age_key=("order","age") if arm=="order" else ("unordered","unordered_age")
    opts=r["candidates"];w=np.asarray(r["weights"]);d=w@np.array([o[key] for o in opts])
    mass=sum(a for a,o in zip(w,opts) if o[age_key] is not None)
    age=sum(a*o[age_key] for a,o in zip(w,opts) if o[age_key] is not None)/mass if mass>0 else None
    return d,age


def channels(v,r,arm):
    output=np.zeros((8,WIDTH-58),np.float32)
    if r["reason"]!="ok":return output
    d,age=mixture(r,arm);w=np.asarray(r["weights"]);opts=r["candidates"]
    start=np.array([o["s"] for o in opts]);lengths=np.array([o["length"] for o in opts])
    p=np.asarray(v.position);delta=w@start-p
    output[:,:17]=[1.,r["nodes"]/80,r["core"]/80,len(opts)/80,lengths.min()/160,
        (w@lengths)/160,-np.sum(w*np.log(w+1e-20))/4.5,*d,age is not None,min(age or 0,160)/80,
        *(i in r["broad"] for i in range(3)),float(w.max()),np.linalg.norm(delta)/80]
    output[:,17]=OFFSETS@delta/max(1,np.abs(delta).sum())
    for i,k in enumerate("FR"):
        sites=[(x,y) for y,row in enumerate(v.memory) for x,ch in enumerate(row) if ch==k]
        if sites:
            points=np.array(sites);dist=np.max(np.abs(points-p),axis=1)
            progress=dist.min()-np.max(np.abs(points[None,:,:]-(p+OFFSETS)[:,None,:]),axis=2).min(1)
            output[:,18+i]=progress;output[:,20+i]=progress*d[i+1]
    return output


class Network(nn.Module):
    def __init__(self,arm="order"):
        super().__init__();self.head=nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("ordered",torch.tensor(arm=="order"))
    def forward(self,x,prior,legal):
        correction=5*(self.head(x).squeeze(-1)/5).tanh()*x[...,58]
        return (prior+correction).masked_fill(~legal,-1e4)


@lru_cache(maxsize=1)
def frozen():
    import hashlib
    if hashlib.sha256(GWEIGHTS.read_bytes()).hexdigest()!="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980":
        raise ValueError("G05 weights changed")
    torch.set_num_threads(1);return public.guard.load_policy(GWEIGHTS).net.eval()


class Policy:
    def __init__(self,net):
        self.net=net.eval();self.arm="order" if bool(net.ordered) else "unordered"
        self.base=public.guard.GuardedPolicy(frozen())
        self.raw=lru_cache(maxsize=128)(self._raw)
        self.history=lru_cache(maxsize=128)(infer)
        self.inputs=lru_cache(maxsize=128)(self._inputs)
        self.scores=lru_cache(maxsize=128)(self._scores)
    @torch.inference_mode()
    def _raw(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        route,b,_,_=self.base.inputs(v);logit=self.base.net(torch.from_numpy(route),torch.from_numpy(b)).numpy()
        prior=np.maximum(-5.,logit-logit.max()).astype(np.float32);mask=public.legal(v);prior[~mask]=-1e4
        return route,prior,mask
    def _inputs(self,v):
        route,p,m=self.raw(v)
        return np.concatenate((route,channels(v,self.history(v),self.arm)),1),p,m
    @torch.inference_mode()
    def _scores(self,v):return self.net(*(torch.from_numpy(a) for a in self.inputs(v))).numpy()
    def __call__(self,v):return MOVES[int(self.scores(v).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1);m=Network()
    m.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"));return Policy(m)
