"""Stock controller with two actual reading registers and a frozen ensemble of sibling-action forecasts."""
from io import BytesIO
import numpy as np
import torch
from torch import nn
import seq_features as F
MOVES=F.MOVES

class SequenceNet(nn.Module):
    def __init__(self,w):
        super().__init__();self.width=w
        self.register_buffer("mu",torch.zeros(w));self.register_buffer("sd",torch.ones(w))
        self.landmark=nn.Sequential(nn.Linear(54,36),nn.LayerNorm(36),nn.SiLU(),nn.Linear(36,28),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(140+w-270,92),nn.LayerNorm(92),nn.SiLU(),nn.Linear(92,60),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(240,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.06),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,23))
    def forward(self,x,m):
        z=((x-self.mu)/self.sd).clamp(-6,6)
        landmarks=self.landmark(z[:,:,:270].reshape(len(x),8,5,54)).flatten(2)
        h=self.action(torch.cat([landmarks,z[:,:,270:]],2))
        maxh=h.masked_fill(~m[:,:,None],-1e4).amax(1,keepdim=True).expand_as(h)
        mean=((h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True)).unsqueeze(1).expand_as(h)
        own=x[:,:,-3].argmax(1);base=h[torch.arange(len(x),device=x.device),own][:,None]
        return self.out(torch.cat([h,h-base,mean,maxh],2))

@torch.inference_mode()
def estimate(models,v,pair):
    x,m,pr,q,phase=F.public(v,pair);xx=torch.from_numpy(x[None]);mm=torch.from_numpy(m[None])
    outs=[]
    for model in models:
        u=model(xx,mm)[0]
        z=torch.cat([u[:,:6].softmax(-1),u[:,6:8],u[:,8:12].sigmoid(),u[:,12:14],u[:,14:20].softmax(-1),u[:,20:]],1)
        outs.append(z.numpy())
    return np.stack(outs),m,pr,q,phase

def choose_scores(est,cfg):
    raw,m,proof,base,phase=est
    power,gate,conservative,weight,postgain,*phase_gains=cfg;old=int(base.argmax())
    reach=raw[:,:,:3].sum(2);survive=raw[:,:,8];robust=raw[:,:,9:12].mean(2)
    rank=.60*survive+.28*reach+.28*robust+.60*raw[:,:,12]+.39*raw[:,:,13]+.14*raw[:,:,2]-.12*np.clip(raw[:,:,6],0,2)
    diff=rank-rank[:,old,None];adv=diff.mean(0)-conservative*diff.std(0)
    valid=proof.copy() if proof.any() else m.copy()
    pre_gain,post_f_gain=phase_gains if phase_gains else (1,postgain)
    scale=pre_gain if phase==0 else post_f_gain if phase==1 else postgain
    if scale==0:return base
    adv*=scale;adv[~valid]=-1e3
    if adv.max()<gate:return base
    norm=np.clip(base-base[old],-50,0);pool=norm[valid&(norm>-49)]
    norm=np.clip(norm/max(.4,float(pool.std()) if len(pool) else 1),-5,0)
    return np.where(valid,weight*norm+power*adv,-1e8)

class Controller:
    def __init__(self,models,cfg,scope):
        self.models=models;self.cfg=cfg;self.scope=scope;self.pair=(None,None)
    def scores(self,v):
        pair=self.pair if v.last_move is not None else (None,None)
        self.pair=v.fuel_distance,v.repair_distance
        phase=F.phase(v)
        if phase==3 or self.scope=="pre" and phase!=0 or self.scope=="post" and phase==0:return F.ordinary(v,pair)
        return choose_scores(estimate(self.models,v,pair),self.cfg)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]

def load(payload):
    data=torch.load(BytesIO(payload),map_location="cpu",weights_only=True);models=[]
    for state in data["states"]:
        m=SequenceNet(data["width"]);m.load_state_dict(state);models.append(m.eval().requires_grad_(False))
    return Controller(models,data["config"],data["scope"])
