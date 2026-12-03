"""Estimate the distribution of hidden exit distance using only known terrain and real gauges."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from budget_risk import HERE, MOVES, active, late_scores, parent, probabilities, routes

LAST_BIN = 160


@lru_cache(2048)
def static(memory, position, goal):
    board=np.frombuffer("".join(memory).encode(),np.uint8).reshape(len(memory),len(memory[0])).copy()
    board[goal[1],goal[0]]=ord("B")
    walk=routes(memory,position,goal)
    x,y=position;tx,ty=goal
    width,height=len(memory[0]),len(memory)
    base=[min(width,height)/32,max(width,height)/32,np.mean(board==63),np.mean(board==35),
          np.sum((board[::2,::2]!=63)&(board[::2,::2]!=35))/20,
          min(x,y,width-x-1,height-y-1)/12,min(tx,ty,width-tx-1,height-ty-1)/12]
    for ch in (b"F",b"R"):
        ys,xs=np.where(board==ch[0])
        for ax,ay in ((x,y),(tx,ty)):
            values=np.maximum(abs(xs-ax),abs(ys-ay))
            base.extend(sorted(values/32))
            values=abs(xs-ax)+abs(ys-ay)
            base.extend(sorted(values/48))
    features=[]
    for a,m in enumerate(MOVES):
        dx,dy=m.value;u,v=x+dx,y+dy
        box=board[min(ty,v):max(ty,v)+1,min(tx,u):max(tx,u)+1]
        line=walk[a]
        pieces=[*base,*list(line/60),*list((line-line[0]).clip(0,120)/45),
                min(abs(u-tx),abs(v-ty))/30,max(abs(u-tx),abs(v-ty))/30,
                np.mean(box==63),np.mean(box==35),len(box.ravel())/(width*height),
                float(abs(dx)+abs(dy)==2)]
        features.append(pieces)
    return np.array(features,np.float32),walk


def features(memory,position,goal,fd,rd,fuel,health):
    geom,costs=static(memory,position,goal)
    scalars=np.array([fd/45,rd/45,fuel/55,health/55,(fd-rd)/40],np.float32)
    extra=np.column_stack((costs[:,0]/max(3,fd),costs[:,0]/max(3,rd))).clip(0,10)
    return np.column_stack((geom,np.tile(scalars,(8,1)),extra)).astype(np.float32),costs


class ExitNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                               nn.Linear(96,64),nn.SiLU(),nn.Linear(64,LAST_BIN+1))

    def forward(self,x):
        return self.net(x)


@lru_cache(1)
def trained():
    obj=torch.load(HERE/"exit-distribution.pt",map_location="cpu",weights_only=True)
    net=ExitNet(len(obj["center"]));net.load_state_dict(obj["state"])
    return net.eval().requires_grad_(False),obj["center"],obj["scale"]


def tail(distribution, bounds, budget):
    k=budget-bounds[:,0]
    cuts=np.arange(distribution.shape[1])[None,:]
    result=(distribution*(cuts>k[:,None])).sum(1)
    result=np.where(k>=LAST_BIN,distribution[:,-1],result)
    known_finish=(bounds[:,1]<200) & (bounds[:,1]<=budget)
    return np.where(known_finish,0.,np.where(bounds[:,0]>budget,1.,result))


def bounded_logits(logits, bounds):
    k=torch.arange(logits.shape[-1],device=logits.device)
    limit=bounds[:,1]-bounds[:,0]
    impossible=(bounds[:,1]<200)[:,None] & (k[None,:]>limit[:,None])
    return logits.masked_fill(impossible,-1e4)


@lru_cache(2048)
@torch.inference_mode()
def exit_risk(v):
    x,y=v.position
    f,cost=features(v.memory,v.position,(x+v.dx,y+v.dy),v.fuel_distance,v.repair_distance,v.fuel,v.health)
    net,center,scale=trained();logits=net(((torch.from_numpy(f)-center)/scale).clamp(-8,8))
    d=bounded_logits(logits,torch.from_numpy(cost)).softmax(-1).numpy()
    cells=np.array([v.window[1+m.value[1]][1+m.value[0]] for m in MOVES])
    return tail(d,cost,np.where(cells=="F",100,v.fuel-1)),tail(d,cost,np.where(cells=="R",200,2*v.health-1))


def options():
    return [(0,0.,0.)]+[(mode,p,d) for mode in (1,2,3) for p,d in
                         ((.20,.10),(.40,.15),(.60,.21),(.80,.28))]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,thresh,margin=params
    if not mode or not active(v):return q,late
    z,legal=probabilities(v,pair)
    if legal.sum()<2:return q,late
    ef,er=exit_risk(v)
    if mode==1:rf,rr=ef,z[:,3]
    elif mode==2:rf,rr=ef,er
    else:rf,rr=.75*ef+.25*z[:,1],.75*er+.25*z[:,3]
    risk=1-(1-rf*z[:,2])*(1-rr*z[:,4])
    if mode==3:risk=(risk+z[:,0])/2
    own=int(q.argmax());good=legal & (q>-1.e5)
    value=-risk+.04*np.clip((q-q[own])/max(.5,q[good].std()),-4,0)
    best=int(np.where(legal,value,-1e6).argmax())
    if risk[own]<thresh or value[best]-value[own]<margin:return q,late
    return np.where(legal,value,-1e6),late
