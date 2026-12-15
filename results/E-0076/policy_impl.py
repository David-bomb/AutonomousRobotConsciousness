"""A common deterministic prefix followed by an optional public inverse-history correction."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("e76_e68_public",ROOT/"results/E-0068/policy_impl.py")
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source);sys.path.insert(0,str(HERE))
from inverse76 import action,infer,phase2,predict
BlindView,MOVES,OFFSETS=source.BlindView,source.MOVES,source.OFFSETS
G=source.G;WIDTH=78


def augment(v,info,arm):
    arr,s=info;d=predict(info,arm);idx=d["idx"];w=d["w"];cols=np.zeros((8,WIDTH-58),np.float32)
    width=len(v.memory[0]);points=np.stack((idx%width,idx//width),axis=1);delta=w@points-np.array(v.position)
    cols[:,:15]=[1.,min(s[1],200)/200,min(len(idx),120)/120,len(idx)/max(1,s[3]),
        d["uncertain"]/len(idx),float(w.max()),-sum(w*np.log(w+1e-20))/6,*d["last"],*d["ever"],
        bool(d["mandatory"]&1),bool(d["mandatory"]&2),min(s[4],160)/160]
    cols[:,15]=OFFSETS@delta/max(1,np.abs(delta).sum())
    for i,k in enumerate("FR"):
        pts=np.array([(x,y) for y,row in enumerate(v.memory) for x,ch in enumerate(row) if ch==k])
        if len(pts):
            base=np.asarray(v.position);progress=np.max(abs(pts-base),1).min()-np.max(abs(pts[None,:,:]-(base+OFFSETS)[:,None,:]),2).min(1)
            cols[:,16+i]=progress;cols[:,18+i]=progress*d["last"][i+1]
    return cols


class Network(nn.Module):
    def __init__(self,arm="replay"):
        super().__init__();self.head=nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias);self.register_buffer("replay",torch.tensor(arm=="replay"))
    def forward(self,x,prior,legal):
        return (prior+5*(self.head(x).squeeze(-1)/5).tanh()*x[...,58]).masked_fill(~legal,-1e4)


class Policy:
    def __init__(self,net):
        self.net=net.eval();self.arm="replay" if bool(net.replay) else "graph"
        self.encoder=source.Policy(source.Network());self.raw=self.encoder.raw
        self.inverse=lru_cache(maxsize=64)(infer);self.inputs=lru_cache(maxsize=128)(self._inputs)
        self.scores=lru_cache(maxsize=128)(self._scores)
    def _inputs(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        if not phase2(v):
            a=action(v);p=np.full(8,-1e4,np.float32);p[a]=0.;m=np.zeros(8,bool);m[a]=True
            return np.zeros((8,WIDTH),np.float32),p,m
        route,p,m=self.raw(v)
        return np.concatenate((route,augment(v,self.inverse(v),self.arm)),1),p,m
    @torch.inference_mode()
    def _scores(self,v):return self.net(*(torch.from_numpy(a) for a in self.inputs(v))).numpy()
    def __call__(self,v):return MOVES[int(self.scores(v).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1);m=Network()
    m.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"));return Policy(m)
