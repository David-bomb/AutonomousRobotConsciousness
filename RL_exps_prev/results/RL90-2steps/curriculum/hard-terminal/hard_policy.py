"""Stock observation and last two actual distance readings are the only policy inputs."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
sys.path[:0]=[str(DIP/'results/RL90-2steps/contact/contact-values'),str(DIP)]
import contact_policy as prior
import numpy as np
import torch
from torch import nn
MOVES=prior.MOVES
def in_scope(v):return prior.ancestor.margin.previous.active(v)
@lru_cache(2048)
def public(v,h):
    x,m,proof,q,_,_=prior.public(v,h);own=int(q.argmax())
    return x,m,proof,q,own
class Net(nn.Module):
    def __init__(self,width):
        super().__init__();self.width=width
        self.register_buffer('mu',torch.zeros(width));self.register_buffer('sd',torch.ones(width))
        self.site=nn.Sequential(nn.Linear(54,24),nn.LayerNorm(24),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(120+width-270,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(48*3,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,m):
        z=((x-self.mu)/self.sd).clamp(-6,6)
        site=self.site(z[:,:,:270].reshape(len(x),8,5,54)).flatten(2)
        h=self.local(torch.cat([site,z[:,:,270:]],2));peak=h.masked_fill(~m[:,:,None],-1000.).amax(1,keepdim=True)
        base=h[torch.arange(len(x),device=x.device),x[:,:,284].argmax(1)][:,None]
        return self.head(torch.cat([h,peak.expand_as(h),h-base],-1))
@torch.inference_mode()
def estimate(models,v,h):
    x,m,proof,q,own=public(v,h);xx=torch.from_numpy(x[None]);mm=torch.from_numpy(m[None])
    outs=[]
    for model in models:
        y=model(xx,mm)[0].numpy();pot=1/(1+np.exp(-np.clip(y[:,0],-30,30)))
        score=.5*pot+.5*y[:,1];outs.append(score-score[own])
    return np.stack(outs),m,proof,q,own
def scores(pred,gate):
    vals,m,proof,q,own=pred;gap,anchor=gate
    valid=proof if proof.any() else m
    delta=vals.mean(0)-.40*vals.std(0)
    raw=(q-q[own]).clip(-50,0);good=raw[valid&(raw>-49)]
    adj=delta+anchor*.18*(raw/max(.40,float(good.std()) if len(good) else 1.)).clip(-5,0)
    adj[~valid]=-1000
    return q if float(adj.max())<gap else adj
class Controller:
    def __init__(self,models,gate):self.models=models;self.gate=gate;self.pair=(None,None)
    def scores(self,v):
        h=self.pair if v.last_move is not None else (None,None);self.pair=(v.fuel_distance,v.repair_distance)
        return scores(estimate(self.models,v,h),self.gate) if in_scope(v) else prior.reference(v,h)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]
def load(payload):
    pkg=torch.load(BytesIO(payload),map_location='cpu',weights_only=True);models=[]
    for state in pkg['states']:
        net=Net(pkg['width']);net.load_state_dict(state);models.append(net.eval().requires_grad_(False))
    return Controller(models,pkg['gate'])
