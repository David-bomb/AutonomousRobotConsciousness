"""Ordinary pre-service action decision. The two registers store the last actual F/R readings."""
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import sys
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
RUN=DIP/"results/RL90-2steps";WIT=RUN/"witness/specific-stations"
sys.path.insert(0,str(WIT))
import station_policy as ancestor
import numpy as np
import torch
from torch import nn
MOVES=ancestor.MOVES
def reference(view,pair):return ancestor.reference(view,pair)

@lru_cache(1)
def frozen_encoder():return ancestor.load((WIT/"frozen.pt").read_bytes()).net

@lru_cache(2048)
def public(view,pair):
    z,m=ancestor.margin.observation(view,pair);q=reference(view,pair);own=int(q.argmax())
    role,grad,near,common,_=ancestor.predict(frozen_encoder(),view,pair)
    pF=role.sum((0,2));pR=role.sum((0,1));order=float(role[0].sum())
    idx=[int(pF.argmax()),int(1-pF.argmax()),2+int(pR.argmax()),2+int(1-pR.argmax()),4]
    _,sc,_,_,_=ancestor.features(view,pair)
    mask=m.copy();pr=ancestor.margin.previous.admissible(view,pair)[:,1].astype(bool)&mask
    score=np.clip(q-q[own],-50,0);pool=score[mask&(score>-49)]
    score=np.clip(score/max(.4,float(pool.std()) if len(pool) else 1.),-5,0)
    real=ancestor.margin.previous.image().gradients(view,pair)
    fsl=view.fuel-view.fuel_distance;rsl=2*view.health-1-view.repair_distance
    movement=np.array([x.value for x in MOVES],np.float32)
    moved=np.array(view.last_move.value if view.moved else (0,0))
    context=np.tile([view.fuel/60,view.health/50,view.fuel_distance/30,view.repair_distance/30,
        fsl/22,rsl/28,(fsl-rsl)/24,order,pF.max(),pR.max(),view.last_move is None,
        0 if pair[0] is None else pair[0]-view.fuel_distance,0 if pair[1] is None else pair[1]-view.repair_distance],(8,1))
    bits=np.concatenate([context,score[:,None],(np.arange(8)==own)[:,None],pr[:,None],(movement@moved)[:,None],
        real,near.reshape(8,6),grad[:,idx[:4]].reshape(8,12),common],1)
    # Native five visible landmark perspectives, followed by the public scores for each possible move.
    state=np.concatenate([z[:,idx].reshape(8,-1),bits],1).astype(np.float32)
    return state,mask,pr,q,near,order

class ContactNet(nn.Module):
    def __init__(self,width):
        super().__init__();self.width=width
        self.register_buffer("mu",torch.zeros(width));self.register_buffer("sd",torch.ones(width))
        self.site=nn.Sequential(nn.Linear(54,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,32),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(32*5+width-270,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.compare=nn.Sequential(nn.Linear(64*4,88),nn.LayerNorm(88),nn.SiLU(),nn.Dropout(.06),nn.Linear(88,64),nn.SiLU(),nn.Linear(64,28))

    def forward(self,x,mask):
        raw=x;z=((x-self.mu)/self.sd).clamp(-6,6)
        sites=self.site(z[:,:,:270].reshape(len(x),8,5,54)).flatten(2)
        h=self.local(torch.cat([sites,z[:,:,270:]],2))
        peak=h.masked_fill(~mask[:,:,None],-1e3).amax(1,keepdim=True).expand_as(h)
        mean=((h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)).unsqueeze(1).expand_as(h)
        own=raw[:,:,284].argmax(1)
        base=h[torch.arange(len(x),device=x.device),own][:,None].expand_as(h)
        return self.compare(torch.cat([h,peak,mean,h-base],2))

@torch.inference_mode()
def forward(models,v,pair):
    x,m,pr,q,near,order=public(v,pair)
    xx=torch.from_numpy(x[None]);mm=torch.from_numpy(m[None])
    outputs=[]
    for model in models:
        out=model(xx,mm)[0]
        value=torch.cat([out[:,:6].softmax(-1),out[:,6:10].softmax(-1),out[:,10:14],out[:,14:20].sigmoid(),
                         out[:,20:26].reshape(8,2,3).softmax(-1).reshape(8,6),out[:,26:28]],1)
        outputs.append(value.numpy())
    return np.stack(outputs),m,pr,q,near,order

def action_value(v,o,near,order,mode):
    # Heads are trained on the real first contact after a forced action and frozen stock continuation.
    pf,pr=o[:,0],o[:,1];arrive=pf+pr+o[:,2]
    viable=o[:,14];robust=o[:,15:18].mean(1);win=o[:,18];utility=o[:,26];direct=o[:,27]
    time=np.clip(o[:,10],0,3.6);stock=np.clip(o[:,11],-1,2);surplus=np.clip(o[:,12],-1,1)
    if mode=="gradient":
        signs=o[:,20:26].reshape(8,2,3);learned=signs[:,:,0]-.2*signs[:,:,2]
        focal=.7*learned+.3*(near[:,:,0]-.2*near[:,:,2])
        return order*focal[:,0]+(1-order)*focal[:,1]
    if mode=="type":return arrive+.4*(pf*order+pr*(1-order))
    if mode=="time":return arrive-.82*time
    if mode=="viable":return 1.2*viable+.32*arrive+.32*robust+.09*surplus
    if mode=="rank":return .75*utility+.35*direct+.46*viable+.20*arrive
    if mode=="terminal":return win
    if mode=="stock":return .70*viable+.45*robust+.22*stock+.20*surplus+.16*arrive-.19*time
    return .78*viable+.34*robust+.30*arrive+.18*win+.42*utility+.15*direct-.15*time

def adjust(v,pair,pred,config):
    mode,power,gate,conservative,base_weight=config
    outs,legal,proven,base,near,order=pred
    old=int(base.argmax());valid=proven.copy() if proven.any() else legal.copy()
    ranks=np.stack([action_value(v,z,near,order,mode) for z in outs])
    diff=ranks-ranks[:,old,None];delta=diff.mean(0)-conservative*diff.std(0)
    delta[~valid]=-100.
    if np.max(delta)<gate:return base
    raw=np.clip(base-base[old],-50.,0.);reasonable=raw[valid&(raw>-49)]
    centered=np.clip(raw/max(.4,float(reasonable.std()) if len(reasonable) else 1.),-5.,0.)
    return np.where(valid,base_weight*centered+power*delta,-1e8)

class Controller:
    def __init__(self,models,config):
        self.models=models;self.config=config;self.pair=(None,None)
    def scores(self,v):
        pair=self.pair if v.last_move is not None else (None,None)
        self.pair=(v.fuel_distance,v.repair_distance)
        if not ancestor.margin.previous.active(v):return reference(v,pair)
        return adjust(v,pair,forward(self.models,v,pair),self.config)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]

def load(payload):
    pkg=torch.load(BytesIO(payload),weights_only=True,map_location="cpu");models=[]
    for state in pkg["states"]:
        model=ContactNet(pkg["width"]);model.load_state_dict(state);models.append(model.eval().requires_grad_(False))
    return Controller(models,pkg["config"])
