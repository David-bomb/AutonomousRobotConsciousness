"""A conditional bridge proposal from the current public memory and two readings."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

progress=module("bridge_progress",HERE.parent/"E-0070/policy_impl.py")
base=progress.base
gate=module("bridge_gate",HERE.parent/"E-0021/gating/policy_impl.py")
sys.path.insert(0,str(HERE))
from bridge_model import STATS,predict
from policy import MOVES,BlindView

H11=HERE.parent/"E-0021/gating/runs/H11-r1/tau-90.pt"
@lru_cache(maxsize=1)
def frozen_gate():
    if base.sha(H11)!="05b2c8d2fd6ebf51b390eb74c21ffdbc4bd4584b4969ece4865cdc41a5485194":raise ValueError("H11 hash")
    return gate.load_policy(H11)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x,p,m):
        bias=2.25*x[...,14]+3*x[...,15]*self.layers(x).squeeze(-1).tanh()
        return (p+bias).masked_fill(~m,-1.e4)

def load_head(path):
    head=Head();head.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return head.eval()

class Policy:
    def __init__(self,head,mode="J",baseline=None):
        self.mode=mode;self.head=head.cpu().eval()
        self.progress=progress.Policy(progress.Head(),"D",baseline)
        self.encode=lru_cache(maxsize=48)(self._encode)
        self.geometry=lru_cache(maxsize=48)(self._geometry)

    @torch.inference_mode()
    def target(self,v):
        x,p,ids,*_=self.progress.encoder.encode(v)
        score=torch.from_numpy(p)+self.progress.baseline.planner.adjust(torch.from_numpy(x)).squeeze(-1)
        a,k=divmod(int(score.argmax()),3)
        w=len(v.memory[0]);px,py=v.position
        pos=py*w+px;goal=(py+v.dy)*w+px+v.dx
        sites=self.progress.encoder.routes.geometry(v.memory,goal)[2]
        return pos,goal,int(sites[ids[a,k]]),k

    @torch.inference_mode()
    def _geometry(self,v):
        p,g,t,k=self.target(v)
        pr=frozen_gate().probs(v);patch=float(pr[2]+pr[5]);pi=float(pr[5])/max(1e-12,patch)
        votes=np.zeros((4,8));stats=dict.fromkeys(STATS,0.)
        gate_ok=patch>=.35
        h,w=len(v.memory),len(v.memory[0])
        if gate_ok and min(h,w)>=6 and h*w<=4096 and p!=t:
            votes,stats=predict(v,g,t,pi)
        if stats["conflict"] or stats["marginal_errors"]:raise AssertionError("Evidence or matched-marginal discrepancy")
        if np.any(votes<0) or votes.sum(1).max()>1+1e-9:raise AssertionError("Invalid proposal mass")
        return votes,stats,gate_ok,patch,pi,t,k

    @torch.inference_mode()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("Standard BlindView required")
        x,p,m,diag=self.progress.encode(v)
        if self.mode=="U":
            votes=np.zeros((4,8));stats=dict.fromkeys(STATS,0.);gate_ok=False;patch=pi=0.;t=-1
        else:
            votes,stats,gate_ok,patch,pi,t,_=self.geometry(v)
            if np.any(votes[:,~diag[0]]>0):raise AssertionError("Nonphysical first command")
        arm=int(self.mode=="M");vote=votes[arm]
        coverage=float(vote.sum())
        ctx=np.stack(np.broadcast_arrays(vote,coverage,patch,pi,stats["blocks"]/4,stats["ess"]/192),axis=-1)
        features=np.concatenate((x,ctx),axis=-1).astype(np.float32)
        return features,p,m,(vote,coverage,stats,gate_ok,t,diag[4],votes)
    @torch.inference_mode()
    def __call__(self,v):
        x,p,m,_=self.encode(v)
        return MOVES[int(self.head(*map(torch.from_numpy,(x,p,m))).argmax())]

def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_head(weights_path))
