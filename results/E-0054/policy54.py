"""Explore all compatible G05 transitions inside unchanged visible memory before overriding it."""
from collections import deque
from functools import lru_cache
import heapq
from itertools import product
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from policy import MOVES, OFFSETS, BlindView, edges
from guard_base import PhysicalNet,GuardedPolicy

NAMES=("goal","frontier","service")


def window(memory,x,y):
    h=len(memory);w=len(memory[0])
    return tuple("".join(memory[j][i] if 0<=i<w and 0<=j<h else "#" for i in range(x-1,x+2))
                 for j in range(y-1,y+2))


def allowed(local):
    return np.array([all(local[cy][cx]!="#" for cx,cy in ((1+dx,1),(1,1+dy),(1+dx,1+dy)))
                     for dx,dy in OFFSETS],bool)


class Visible:
    def __init__(self,memory):
        self.memory=memory;self.h=len(memory);self.w=len(memory[0])
        self.cells=np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(self.h,self.w)
        self.stations=[np.argwhere(self.cells==ord(k))[:,::-1] for k in "FR"]
        self.limits=lru_cache(maxsize=256)(self._limits)
        self.windows=lru_cache(maxsize=256)(lambda x,y:window(memory,x,y))

    def _limits(self,x,y,k):
        sites=self.stations[k]
        if not len(sites):return None
        return int(np.abs(sites-np.array([x,y])).max(1).min())

    def readings(self,x,y,prior,k):
        lower=self.limits(x,y,k)
        if prior is None:return () if lower==0 else (None,)
        if lower is None:return ()
        if lower==0:return (0,) if prior<=1 else ()
        return tuple(range(max(lower,1,prior-1),prior+2))


def step(v,a):
    x,y=v.position;dx,dy=map(int,OFFSETS[a])
    moved="#" not in (v.window[1][1+dx],v.window[1+dy][1],v.window[1+dy][1+dx])
    return (x+dx,y+dy,moved) if moved else (x,y,False)


def successors(root,v,a,visible):
    x,y,moved=step(v,a)
    gx=root.position[0]+root.dx;gy=root.position[1]+root.dy
    if (x,y)==(gx,gy):return "goal",()
    win=visible.windows(x,y)
    if any("?" in line for line in win):return "reveal",()
    if (x,y)==root.position:
        pairs=((root.fuel_distance,root.repair_distance),)
    elif not moved:
        pairs=((v.fuel_distance,v.repair_distance),)
    else:
        fs=visible.readings(x,y,v.fuel_distance,0);rs=visible.readings(x,y,v.repair_distance,1)
        if not fs or not rs:return "inconsistent",()
        pairs=product(fs,rs)
    return "inside",tuple(BlindView(root.memory,win,(x,y),gx-x,gy-y,f,r,MOVES[a],moved) for f,r in pairs)


def certify(root,visible,act,budget=48):
    queue=deque([root]);seen={root}
    while queue:
        v=queue.popleft()
        why,children=successors(root,v,act(v),visible)
        if why!="inside":return False,why,len(seen)
        for nxt in children:
            if nxt in seen:continue
            if len(seen)>=budget:return False,"budget",len(seen)
            seen.add(nxt);queue.append(nxt)
    return True,"closed",len(seen)


class Escape:
    def __init__(self,visible,goal):
        cells=visible.cells;h,w=cells.shape
        self.w=w;self.h=h
        s,e,c1,c2=edges(h,w)
        unknown=cells.ravel()==ord("?")
        roads=cells.ravel()!=ord("#")
        possible=roads[s]&roads[e]&roads[c1]&roads[c2]
        speculative=unknown[s]|unknown[e]|unknown[c1]|unknown[c2]
        matrix=csr_matrix((1.+.65*speculative[possible],(s[possible],e[possible])),shape=(w*h,w*h))
        target=goal[1]*w+goal[0];self.to_goal=dijkstra(matrix,indices=target)
        self.to_service=[]
        for kind in visible.stations:
            ids=kind[:,1]*w+kind[:,0]
            self.to_service.append(dijkstra(matrix,indices=ids,min_only=True) if len(ids) else np.full(w*h,np.inf))
        known=possible&~speculative
        graph=csr_matrix((np.ones(int(known.sum()),np.uint8),(s[known],e[known])),shape=(w*h,w*h))
        reveals=(ndimage.maximum_filter(unknown.reshape(h,w).astype(np.uint8),size=3,mode="constant")>0)
        self.reveals=reveals.ravel()
        sources=np.flatnonzero(reveals.ravel()&roads&~unknown)
        field=np.full(w*h,np.inf);queue=[]
        for p in sources:
            y,x=divmod(int(p),w)
            field[p]=.45*max(abs(x-goal[0]),abs(y-goal[1]));queue.append((field[p],int(p)))
        heapq.heapify(queue)
        while queue:
            d,p=heapq.heappop(queue)
            if field[p]!=d:continue
            for q in graph.indices[graph.indptr[p]:graph.indptr[p+1]]:
                if field[q]<=d+1:continue
                field[q]=d+1;heapq.heappush(queue,(d+1,int(q)))
        self.to_front=field

    def proposals(self,v,base):
        valid=allowed(v.window)
        if not valid.any():
            valid[base]=True
            return (base,base,base),np.zeros((8,16),np.float32),valid
        if valid.sum()>1:valid[base]=False
        x,y=v.position;gx=x+v.dx;gy=y+v.dy
        ids=np.flatnonzero(valid)
        pos=y*self.w+x;near=pos+OFFSETS[ids,0]+self.w*OFFSETS[ids,1]
        dg=self.to_goal[near];df=self.to_front[near]
        def best(cost,fallback):
            return int(ids[np.argmin(cost)]) if np.isfinite(cost).any() else fallback
        goal=best(dg,int(ids[0]));front=best(df,goal)
        near_services=[(r,k) for k,r in enumerate((v.fuel_distance,v.repair_distance)) if r is not None and 0<r<=4]
        selected=min(near_services)[1] if near_services else None
        service=best(self.to_service[selected][near],front) if selected is not None else front
        choices=(goal,front,service)
        ctx=np.zeros((8,16),np.float32)
        for i,q in zip(ids,near):
            yy,xx=divmod(int(q),self.w)
            norms=[]
            for ds in (self.to_goal,self.to_front,*self.to_service):
                norms.append(np.clip(ds[pos]-ds[q],-3,3) if np.isfinite(ds[pos]) and np.isfinite(ds[q]) else 0.)
            dx,dy=map(int,OFFSETS[i])
            previous=v.last_move.value if v.last_move is not None else (0,0)
            ctx[i]=[*norms,i==goal,i==front,i==service,self.reveals[q],i==base,
                    previous==(dx,dy),previous==(-dx,-dy),len(ids)/8,
                    max(abs(x-gx),abs(y-gy))-max(abs(xx-gx),abs(yy-gy)),
                    (dx*(gx-x)+dy*(gy-y))/max(1,abs(gx-x)+abs(gy-y)),
                    v.fuel_distance is not None and v.fuel_distance<=4,
                    v.repair_distance is not None and v.repair_distance<=4]
        return choices,ctx,valid


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard=PhysicalNet().requires_grad_(False)
        self.select=nn.Sequential(nn.Linear(16,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.select[-1].weight);nn.init.zeros_(self.select[-1].bias)
        self.register_buffer("variant",torch.tensor(0))

    def forward(self,ctx,prior,mask):
        return (prior+3*self.select(ctx).squeeze(-1).tanh()).masked_fill(~mask,-1e4)


class Encoder:
    def __init__(self,net,mode):
        self.net=net;self.mode=mode;self.guard=GuardedPolicy(net.guard)
        self.action=lru_cache(maxsize=1800)(self._action)
        self.visible=lru_cache(maxsize=3)(Visible)
        self.escape=lru_cache(maxsize=3)(lambda memory,goal:Escape(self.visible(memory),goal))
        self.encode=lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _action(self,v):
        x,old,_,_=self.guard.inputs(v)
        return int(self.net.guard(torch.from_numpy(x),torch.from_numpy(old)).argmax())

    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        a=self.action(v);cert,cause,n=certify(v,self.visible(v.memory),self.action)
        ctx=np.zeros((8,16),np.float32);mask=np.zeros(8,bool);mask[a]=True
        prior=np.zeros(8,np.float32)
        if cert and self.mode!="off":
            x,y=v.position
            choices,ctx,mask=self.escape(v.memory,(x+v.dx,y+v.dy)).proposals(v,a)
            prior[choices[NAMES.index(self.mode)]]=1.
        return ctx,prior,mask,a,cause,n


class Policy:
    def __init__(self,net):
        self.net=net.eval();self.enc=Encoder(net,NAMES[int(net.variant)])

    @torch.no_grad()
    def __call__(self,v):
        ctx,prior,mask,*_=self.enc.encode(v)
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in (ctx,prior,mask))).argmax())]


def load_policy(weights_path):
    net=Model();net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net)
