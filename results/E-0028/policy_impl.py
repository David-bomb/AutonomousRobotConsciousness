"""Stateless ring specialist, gated by the frozen BlindView classifier."""
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.util
import sys

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


gate=module("rg_frozen_gate",ROOT/"results/E-0021/gating/policy_impl.py")
contours=module("rg_contours",HERE/"contours.py")
itinerary=gate.h.itinerary
BlindView,MOVES,OFFSETS=gate.BlindView,gate.MOVES,gate.h.OFFSETS
BASE=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
FAMILY=ROOT/"results/E-0021/gating/runs/H11-r1/teacher.pt"
PINS={BASE:"2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695",
      FAMILY:"05b2c8d2fd6ebf51b390eb74c21ffdbc4bd4584b4969ece4865cdc41a5485194",
      ROOT/"results/E-0020/itinerary/policy_impl.py":"699f538527294dee81890fc216d015c5416c05f82b37a20a89cc079d35ad31bf",
      ROOT/"results/E-0021/gating/policy_impl.py":"635d7622919677148954e384855c6e909ef79e94c5c88c5a367130fcd6d521b2"}


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(8,1,bias=False)
        self.hidden=nn.Sequential(nn.Linear(8,12),nn.Tanh(),nn.Linear(12,1))
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[0,0]=6
            self.hidden[-1].weight.zero_()
            self.hidden[-1].bias.zero_()

    def forward(self,features,base):
        values=base+(self.linear(features)+self.hidden(features)).squeeze(-1)
        return torch.where(base > -1000,values,-10000.)


def dependencies():
    for path,expected in PINS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"dependency hash mismatch: {path.name}")
    base=itinerary.Network().eval().requires_grad_(False)
    base.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return base,gate.load_policy(FAMILY).model


class Policy:
    def __init__(self,head,frozen,mode="full"):
        self.head=head
        self.base,family_model=frozen
        self.family=gate.Policy(family_model)
        self.mode=mode
        self.encoder=itinerary.RouteEncoder()
        self.fields=lru_cache(maxsize=2)(lambda m,g: contours.worlds(m,g,gate.h.edges))
        self.encode=lru_cache(maxsize=128)(self._encode)

    @torch.no_grad()
    def _encode(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        route,prior=self.encoder.encode(view)
        base=self.base(torch.from_numpy(route),torch.from_numpy(prior)).numpy()
        blank=np.zeros((8,8),np.float32)
        if self.mode=="off":
            return base,blank,False,False,0.,(0.,False,False)
        prob=float(self.family.probs(view)[gate.FAMILIES.index("rings")])
        admitted=prob>=.70
        legal=np.flatnonzero(base > -1000)
        if not admitted or len(legal)<2:
            return base,blank,admitted,False,prob,(0.,False,False)
        x,y=view.position
        h,w=len(view.memory),len(view.memory[0])
        pos=y*w+x
        goal=(y+view.dy)*w+x+view.dx
        ds,sites=self.fields(view.memory,goal)
        if not len(ds):
            return base,blank,admitted,False,prob,(0.,False,False)
        _,_,_,kinds,evidence,first,second=self.encoder.geometry(view.memory,goal)
        seen=evidence.copy()
        readings=(None,view.fuel_distance,view.repair_distance)
        for k in (1,2):
            if readings[k] is None or readings[k]==0:
                seen[k]=1.
        if view.moved and view.last_move is not None:
            lx,ly=view.last_move.value
            previous=view.memory[y-ly][x-lx]
            if previous in "FR":
                seen["FR".index(previous)+1]=1.
        available=np.array([True,readings[1] is not None,readings[2] is not None])
        keep=((first==0)|((sites[first]!=pos)&available[kinds[first]])) & ((second==0)|available[kinds[second]])
        first,second=first[keep],second[keep]
        initial=ds[:,first,pos]
        middle=ds[:,first,sites[second]]
        total=initial+middle+ds[:,second,goal]
        merit=total.astype(float)
        for k in (1,2):
            delay=np.where(kinds[first]==k,initial,np.where(kinds[second]==k,initial+middle,total))
            merit+=1.65*(1.-seen[k])*delay
        merit[(initial>=10000)|(middle>=10000)|(ds[:,second,goal]>=10000)]=np.inf
        destinations=pos+OFFSETS[legal,0]+w*OFFSETS[legal,1]
        onward=ds[:,first[:,None],destinations[None,:]]
        downhill=(onward+1==initial[:,:,None])
        merit[~downhill.any(-1)]=np.inf
        best=merit.min(1)
        valid=np.isfinite(best)
        if not valid.any():
            return base,blank,admitted,False,prob,(0.,False,False)
        best_actions=(downhill & (merit==best[:,None])[:,:,None]).any(axis=1)[valid]
        votes=best_actions/best_actions.sum(axis=1,keepdims=True)
        errors=np.zeros(len(ds))
        readings_differ=False
        for k in (1,2):
            if readings[k] is None:
                continue
            near=ds[:,kinds==k,pos].min(axis=1,initial=10000)
            readings_differ |= bool(np.ptp(near[valid])>0)
            errors+=np.where(near>=10000,50,np.abs(near-readings[k]))
        errors=errors[valid]
        smallest=float(errors.min())
        raw=votes.mean(axis=0)
        weight=np.exp(-.65*(errors-smallest))
        fitted=(weight@votes)/weight.sum()/(1.+.25*smallest)
        z=blank
        z[legal,0]=raw if self.mode=="uniform" else fitted
        z[legal,1]=raw
        z[legal,2]=prob
        z[legal,3]=1.-sum(row.count("?") for row in view.memory)/(w*h)
        z[legal,4]=min(1.,smallest/10)
        z[legal,5]=np.clip((base[legal]-base[legal].max())/6,-1,0)
        if view.moved and view.last_move is not None:
            z[legal,6]=(OFFSETS[legal]==-np.array(view.last_move.value)).all(1)
        at=min(x,y,w-1-x,h-1-y)
        nx,ny=x+OFFSETS[legal,0],y+OFFSETS[legal,1]
        z[legal,7]=np.minimum.reduce([nx,ny,w-1-nx,h-1-ny])!=at
        disagree=bool(np.any(best_actions!=best_actions[0]))
        return base,z,admitted,True,prob,(smallest,disagree,readings_differ)

    @torch.no_grad()
    def __call__(self,view):
        base,z,_,active,_,_=self.encode(view)
        if not active:
            return MOVES[int(base.argmax())]
        dev=self.head.linear.weight.device
        logits=self.head(torch.as_tensor(z,device=dev),torch.as_tensor(base,device=dev))
        return MOVES[int(logits.argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    head=Head()
    head.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(head.eval(),dependencies())
