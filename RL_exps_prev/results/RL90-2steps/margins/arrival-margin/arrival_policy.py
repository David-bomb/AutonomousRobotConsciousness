"""Выбор хода по штатному наблюдению и двум предыдущим показаниям ресурсов."""
import ctypes as ct
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import sys

for setting in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[setting]="1"
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),
         Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
RUN=DIP/"results/RL90-2steps"
FUEL=RUN/"transfer/first-choice"
sys.path.insert(0,str(FUEL))
import first_policy as previous
import numpy as np
import torch
from torch import nn
MOVES=previous.MOVES
NF=54
_view=ct.CDLL(str(HERE/"margin_view.dll")).observe
_view.argtypes=[ct.c_char_p,*([ct.c_int]*11),np.ctypeslib.ndpointer(np.float32),np.ctypeslib.ndpointer(np.uint8)]
_view.restype=ct.c_int


@lru_cache(4096)
def observation(v,pair):
    x=np.empty((8,5,NF),np.float32)
    m=np.empty(8,np.uint8)
    w=len(v.memory[0])
    count=_view("".join(v.memory).encode(),w,len(v.memory),v.position[0]+w*v.position[1],v.fuel,v.health,
                v.fuel_distance,v.repair_distance,MOVES.index(v.last_move) if v.last_move else -1,int(bool(v.moved)),
                *(-1 if z is None else z for z in pair),x,m)
    assert count==NF
    return x,m.astype(bool)


class MarginNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(NF+2,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,36),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(36*4,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,8))

    def forward(self,x,sign,mask):
        sign=sign[:,:,None,:].expand(-1,-1,5,-1)
        h=self.encode(torch.cat([x,sign],dim=-1))
        finite=h.masked_fill(~mask[:,:,None,None],-1e3)
        site=finite.amax(1,keepdim=True).expand_as(h)
        act=h.amax(2,keepdim=True).expand_as(h)
        global_context=site.amax(2,keepdim=True).expand_as(h)
        return self.predict(torch.cat([h,site,act,global_context],-1))


CAL_INPUT=101


class ActionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(CAL_INPUT,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(48*3,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,8))

    def forward(self,x,m,own):
        h=self.encode(x)
        peak=h.masked_fill(~m[:,:,None],-1e3).amax(1,keepdim=True).expand_as(h)
        original=h[torch.arange(len(own),device=own.device),own][:,None,:].expand_as(h)
        return self.head(torch.cat([h,peak,original],dim=-1))


@lru_cache(1)
def fuel_head():
    return previous.load((FUEL/"frozen.pt").read_bytes())


@lru_cache(4096)
def reference(v,pair):
    if not previous.active(v):return previous.baseline(v,pair)
    ctrl=fuel_head()
    return previous.adjusted(v,pair,previous.predict(ctrl.net,v,pair),ctrl.config)


@torch.inference_mode()
def predictions(net,v,pair,cal=None):
    x,mask=observation(v,pair)
    sign=previous.image().gradients(v,pair)
    z=net(torch.from_numpy(x[None]),torch.from_numpy(sign[None].astype(np.float32)),torch.from_numpy(mask[None]))
    posterior=z[0].sigmoid().numpy()
    correction=None
    if cal is not None:
        xx,own=cal_features(v,pair,posterior,mask,sign)
        correction=cal(torch.from_numpy(xx[None]),torch.from_numpy(mask[None]),torch.tensor([own]))[0].sigmoid().numpy()
    return posterior,mask,sign,correction


def cal_features(v,pair,z,mask,sign):
    base=reference(v,pair);original=previous.baseline(v,pair)
    m,old,viable,pref,gradient=previous.frozen_posteriors(v,pair)
    own=int(base.argmax())
    def centered(values):
        return np.clip((values-values[mask].max())/max(.4,float(values[mask].std())),-5,0)
    delta=z-z[mask].max(axis=0,keepdims=True)
    facts=previous.admissible(v,pair)
    context=np.array([v.fuel/50,(2*v.health-1)/50,v.fuel_distance/35,v.repair_distance/35,
                      np.clip((v.fuel-v.fuel_distance)/12,-3,3),
                      np.clip((2*v.health-1-v.repair_distance)/12,-3,3),
                      0 if pair[0] is None else pair[0]-v.fuel_distance,
                      0 if pair[1] is None else pair[1]-v.repair_distance],np.float32)
    x=np.column_stack([z.reshape(8,-1),delta.reshape(8,-1),centered(base),centered(original),
            np.arange(8)==own,np.arange(8)==old,viable,np.clip(pref/7,-3,3),gradient,sign,facts[:,1],
            np.minimum(facts[:,3:5],100)/40,np.tile(context,(8,1))]).astype(np.float32)
    assert x.shape==(8,CAL_INPUT)
    x[~mask]=0
    return x,own


def adjust(v,pair,pred,config):
    z,mask,sign,cal=pred
    base=reference(v,pair)
    own=int(base.argmax())
    power,threshold,direction,other,minimum,mode=config
    # Outputs: feasible now, after 2/4 extra pre and post moves, two tolerances, progress.
    robust=.30*z[:,:,0]+.14*z[:,:,1]+.20*z[:,:,2]+.10*z[:,:,3]+.16*z[:,:,4]+.06*z[:,:,5]+.04*z[:,:,6]
    # Crossing B ends the episode immediately. Post-contact travel is irrelevant there.
    robust[:,4]=.49*z[:,4,0]+.22*z[:,4,1]+.23*z[:,4,2]+.06*z[:,4,5]
    robust[~mask]=0
    suitable=mask.copy()
    if mode>=2:
        x,_=observation(v,pair)
        # Public optimistic lengths and true current nearest-type readings yield necessary conditions.
        nearest=np.array([v.fuel_distance]*2+[v.repair_distance]*2+[0])
        first=np.maximum(1+np.rint(x[:,:,19]*35-x[:,:,20]),nearest)
        tail=np.rint(x[:,:,34]*35)
        possible=(first<=v.fuel)&(first<=2*v.health)
        possible[:,:2]&=first[:,:2]+tail[:,:2]<=2*v.health
        possible[:,2:4]&=first[:,2:4]+tail[:,2:4]<=v.fuel
        hit=x[:,:,53]>.5
        possible&=~hit.any(1,keepdims=True)|hit
        physical=previous.admissible(v,pair)[:,1].astype(bool)
        possible&=physical[:,None]&mask[:,None]
        if possible.any():
            robust=np.where(possible,robust,0)
            suitable=possible.any(1)
        else:
            possible=np.broadcast_to(mask[:,None],robust.shape)
    else:
        possible=np.broadcast_to(mask[:,None],robust.shape)
    by_site=robust.max(0)
    value=robust+direction*z[:,:,7]+.12*np.column_stack([sign[:,0],sign[:,0],sign[:,1],sign[:,1],np.zeros(8)])
    value=np.where(possible,value,-2.)
    # An action may preserve several first-site options even when its top option changes.
    if mode%2==0:
        rank=np.max(value+by_site[None,:]*.32,axis=1)+other*np.partition(robust,-2,axis=1)[:,-2]
    else:
        option=np.exp((by_site-by_site.max())*10);option=option/option.sum()
        rank=(value@option)+other*robust.max(1)
    if mode>=4:
        # Calibration learned physical viability, retained alternatives and full-route regret against the prior.
        q=.44*cal[:,0]+.15*cal[:,1]+.14*cal[:,2]+.06*cal[:,3]+.06*cal[:,4]+.05*cal[:,6]+.10*cal[:,7]
        rank=.25*rank+1.35*q+direction*cal[:,5]
    rank=np.where(suitable,rank,-1e3)
    advantage=rank[suitable].max()-rank[own]
    confidence=by_site.max()
    if advantage<threshold or confidence<minimum:return base
    centered=np.clip((base-base[own])/max(.4,float(base[mask].std())),-6,0)
    return np.where(suitable,centered+power*(rank-rank[own]),-1e8)


class Controller:
    def __init__(self,net,config,cal=None):
        self.net=net
        self.cal=cal
        self.config=config
        self.previous=(None,None)

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        self.previous=(view.fuel_distance,view.repair_distance)
        if not previous.active(view):return reference(view,pair)
        return adjust(view,pair,predictions(self.net,view,pair,self.cal),self.config)


def load(weights):
    pack=torch.load(BytesIO(weights),weights_only=True,map_location="cpu")
    net=MarginNet()
    net.load_state_dict(pack["state"])
    cal=None
    if pack["config"][-1]>=4:
        cal=ActionNet()
        cal.load_state_dict(pack["cal_state"])
        cal.requires_grad_(False).eval()
    return Controller(net.requires_grad_(False).eval(),pack["config"],cal)
