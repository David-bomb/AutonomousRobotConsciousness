"""Shortest revealed routes and their first-service requirements, computed from BlindView."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

from policy import BlindView, MOVES, OFFSETS, edges
from itinerary_base import Network, RouteEncoder


def frontier(values):
    """Keep resource-delay pairs that are minimal for both resources."""
    best_repair=float("inf")
    result=[]
    for fuel,repair in sorted(set(values)):
        if repair<best_repair:
            result.append((fuel,repair))
            best_repair=repair
    return tuple(result)


class Routes:
    def __init__(self,memory,goal,slack):
        self.slack=slack
        h=len(memory)
        w=len(memory[0])
        self.w=w
        grid=np.frombuffer("".join(memory).encode("ascii"),np.uint8).copy()
        self.goal=goal[1]*w+goal[0]
        grid[self.goal]=ord("B")
        self.grid=grid
        self.kinds=(ord("F"),ord("R"))
        start,end,xside,yside=edges(h,w)
        open_edge=np.ones(len(start),bool)
        known_edge=open_edge.copy()
        for indices in (start,end,xside,yside):
            open_edge &= grid[indices]!=ord("#")
            known_edge &= grid[indices]!=ord("?")
        known_edge &= open_edge
        def graph(mask):
            return csr_matrix((np.ones(int(mask.sum()),np.uint8),(start[mask],end[mask])),shape=(w*h,w*h))
        optimistic=graph(open_edge)
        known=graph(known_edge)
        self.known=dijkstra(known,indices=self.goal,unweighted=True)
        self.lower=dijkstra(optimistic,indices=self.goal,unweighted=True)
        self.nearest=[]
        for kind in self.kinds:
            sources=np.flatnonzero(grid==kind)
            self.nearest.append(dijkstra(optimistic,indices=sources,min_only=True,unweighted=True)
                                if len(sources) else np.full(len(grid),np.inf))
        self.delta={tuple(offset):i for i,offset in enumerate(OFFSETS)}
        self.children={}
        self.plans={self.goal:((0,0),)}
        for p in np.argsort(self.known):
            if not np.isfinite(self.known[p]):break
            if p==self.goal or self.known[p]>self.lower[p]+slack:continue
            y,x=divmod(int(p),w)
            alternatives=[]
            for q in known.indices[known.indptr[p]:known.indptr[p+1]]:
                if self.known[q]!=self.known[p]-1 or q not in self.plans:continue
                yy,xx=divmod(int(q),w)
                action=self.delta[(xx-x,yy-y)]
                for f,r in self.plans[q]:
                    fuel=1 if grid[q] in (self.kinds[0],ord("B")) else f+1
                    repair=1 if grid[q] in (self.kinds[1],ord("B")) else r+1
                    alternatives.append((action,fuel,repair))
            if not alternatives:continue
            self.children[p]=alternatives
            limits=self.limits(p,[v[p] for v in self.nearest],True)
            retained=frontier((f,r) for _,f,r in alternatives if f<=limits[0] and r<=limits[1])
            if retained:self.plans[p]=retained

    def limits(self,p,readings,entered):
        values=[]
        for k,r in enumerate(readings):
            if entered and self.grid[p]==self.kinds[k]:
                values.append((100,199)[k])
            else:
                nearest=np.inf if r is None else r
                values.append(max(1,min(self.lower[p],nearest))+self.slack)
        return values

    def eligible(self,v,plain):
        x,y=v.position
        p=y*self.w+x
        if p not in self.children:return []
        readings=(v.fuel_distance,v.repair_distance)
        limits=self.limits(p,readings,v.moved is True)
        if plain and any(r is not None and r<self.known[p] for r in readings):return []
        return [(a,f,r) for a,f,r in self.children[p] if f<=limits[0] and r<=limits[1]]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Network().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(16,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("variant",torch.tensor(0))

    def forward(self,features,prior,mask):
        return (prior+3*self.head(features).squeeze(-1).tanh()).masked_fill(~mask,-1e4)


class Encoder:
    def __init__(self,model,mode):
        self.model=model
        self.mode=mode
        self.base=RouteEncoder()
        self.routes=lru_cache(maxsize=3)(Routes)
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        values,bias=self.base.encode(v)
        base=int(self.model.base(torch.from_numpy(values),torch.from_numpy(bias)).argmax())
        x,y=v.position
        routes=self.routes(v.memory,(x+v.dx,y+v.dy),6 if self.mode=="soft" else 0)
        eligible=routes.eligible(v,self.mode=="plain")
        features=np.zeros((8,16),np.float32)
        mask=np.zeros(8,bool)
        prior=np.zeros(8,np.float32)
        if not eligible:
            mask[base]=True
            return features,prior,mask,base,0,base
        p=y*routes.w+x
        ordered=sorted(eligible,key=lambda v:(v[0]!=base,v[1]+v[2],v[0],v[1]))
        chosen=ordered[0][0]
        if self.mode=="off":
            mask[base]=True
            return features,prior,mask,base,len(eligible),chosen
        if self.mode=="soft":mask[base]=True
        if not v.last_move:prev=(0,0)
        else:prev=v.last_move.value
        for a,f,r in reversed(ordered):
            mask[a]=True
            dx,dy=OFFSETS[a]
            q=p+dx+dy*routes.w
            features[a]=[a==base,1.,min(f,100)/100,min(r,199)/199,min(routes.known[p],200)/200,
                         min(routes.lower[p],200)/200,(routes.known[p]-routes.lower[p])/8,
                         routes.grid[q]==ord("F"),routes.grid[q]==ord("R"),q==routes.goal,
                         v.fuel_distance is None,v.repair_distance is None,
                         min(v.fuel_distance or 0,100)/100,min(v.repair_distance or 0,199)/199,
                         prev==(dx,dy),prev==(-dx,-dy)]
        if self.mode=="soft" and not features[base,1]:
            features[base,0]=1.
        prior[chosen]=1.
        return features,prior,mask,base,len(eligible),chosen


class Policy:
    def __init__(self,model):
        self.model=model.eval()
        self.enc=Encoder(model,("strict","soft")[int(model.variant)])

    @torch.no_grad()
    def __call__(self,v):
        features,prior,mask,*_=self.enc.encode(v)
        result=self.model(*(torch.from_numpy(a) for a in (features,prior,mask)))
        return MOVES[int(result.argmax())]


def load_policy(weights_path):
    model=Model()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model)
