"""Предсервисная поправка к замороженной wave4. Единственные регистры — предыдущие F и R."""
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import sys

for setting in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[setting]="1"
for setting in ("RL90_POSTERIOR","RL90_COUPLED"):
    os.environ.pop(setting,None)
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),
         Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
RUN=DIP/"results/RL90-2steps"
sys.path[:0]=[str(RUN/"wave4"),str(RUN/"fuelreturn"),str(DIP)]
from fuel_policy import coverage, image, load as load_wave4
from runtime import frozen_posteriors, late, MOVES
from path_model import data as path_inputs
from survival import admissible


@lru_cache(1)
def backend():
    return load_wave4()


@lru_cache(12288)
def baseline(v,pair):
    return backend().scores(v,pair)


@lru_cache(4096)
def active(v):
    return max(coverage(v.memory))<9 and late().decide(v) is None


def cheb(p,q):
    return max(abs(p[0]-q[0]),abs(p[1]-q[1]))


@lru_cache(256)
def places(memory):
    return [[(x,y) for y,line in enumerate(memory) for x,c in enumerate(line) if c==kind] for kind in "FR"]


@lru_cache(4096)
def inputs(v,pair):
    base=baseline(v,pair)
    m,own,viable,pref,path=frozen_posteriors(v,pair)
    core=path_inputs(v,pair)[0]
    spatial=image().gradients(v,pair)
    proof=admissible(v,pair)
    fsites,rsites=places(v.memory)
    p=v.position
    goal=(p[0]+v.dx,p[1]+v.dy)
    dF,dR=v.fuel_distance,v.repair_distance
    fuel,health=v.fuel,2*v.health-1
    lo=min(cheb(f,r) for f in fsites for r in rsites)
    # Infer candidate service sites and possible subsequent service/goal using only known locations.
    geographic=[]
    for sites,other,d,stock,other_stock in [(fsites,rsites,dF,fuel,health),(rsites,fsites,dR,health,fuel)]:
        candidates=[s for s in sites if cheb(p,s)<=d]
        if not candidates:
            candidates=sites
        tail_other=min(cheb(s,t) for s in candidates for t in other)
        tail_goal=min(cheb(s,goal) for s in candidates)
        geographic.extend((d/45,(stock-d)/20,(other_stock-d)/35,len(candidates)/2,
                           tail_other/35,tail_goal/50,(other_stock-d-min(tail_other,tail_goal))/25,
                           (other_stock-2*d-(dR if sites is fsites else dF))/45,
                           min(cheb(p,s) for s in candidates)/max(d,1)))
    xx=[]
    for index,move in enumerate(MOVES):
        dx,dy=move.value
        nxt=p[0]+dx,p[1]+dy
        endpoints=[]
        for sites in (fsites,rsites,[goal]):
            endpoints.append(min(cheb(p,s) for s in sites)-min(cheb(nxt,s) for s in sites))
        xx.append([*endpoints, float(index==own),viable[index],np.clip(pref[index]/5,-3,3),
                   np.clip((base[index]-base[m].max())/max(.3,base[m].std()),-5,0),
                   *path[index],*spatial[index],proof[index,1],*np.minimum(proof[index,2:5],100)/50,
                   path[index,0]-path[index,1],spatial[index,0]-spatial[index,1],lo/35,*geographic])
    features=np.concatenate([core,np.asarray(xx,np.float32)],axis=1)
    features[~m]=0.
    return features,m,base,path,spatial


class FirstHead(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(size,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,4))
        self.order=nn.Sequential(nn.Linear(40,24),nn.SiLU(),nn.Linear(24,3))

    def forward(self,x,mask):
        h=self.features(x)
        ctx=h.masked_fill(~mask[:,:,None],-1e4).amax(1)
        return self.action(torch.cat((h,ctx[:,None].expand_as(h)),-1)),self.order(ctx)


@torch.inference_mode()
def predict(net,v,pair):
    x,m,base,path,space=inputs(v,pair)
    act,order=net(torch.from_numpy(x[None]),torch.from_numpy(m[None]))
    return act[0].sigmoid().numpy(),order[0].sigmoid().numpy()


def adjusted(v,pair,output,config):
    _,legal,base,path,space=inputs(v,pair)
    act,order=output
    own=int(base.argmax())
    good,optimal,learn_f,learn_r=act.T
    single,minimum,weight,gate=config
    advantage=order[0]-order[1]
    if single and (advantage<gate or order[0]<.52):
        return base
    fprob=.35*path[:,0]+.45*space[:,0]+.20*learn_f
    if single:
        guide=fprob+minimum*good+.18*optimal
    else:
        rprob=.35*path[:,1]+.45*space[:,1]+.20*learn_r
        p=np.clip(.5+.85*advantage+.30*(order[2]-.5),0,1)
        guide=minimum*good+.24*optimal+p*fprob+(1-p)*rprob
    centered=np.clip((base-base[own])/max(.4,float(base[legal].std())),-5,0)
    return np.where(legal,centered+weight*(guide-guide[own]),-1e8)


class Controller:
    def __init__(self,net,config):
        self.net=net
        self.config=config
        self.previous=(None,None)

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        self.previous=(view.fuel_distance,view.repair_distance)
        if not active(view):
            return baseline(view,pair)
        return adjusted(view,pair,predict(self.net,view,pair),self.config)


def load(weights):
    pack=torch.load(BytesIO(weights),map_location="cpu",weights_only=True)
    net=FirstHead(pack["size"])
    net.load_state_dict(pack["state"])
    net.requires_grad_(False).eval()
    return Controller(net,pack["config"])
