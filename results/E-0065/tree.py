"""Conditional weighted spanning trees on labelled physical doors."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.sparse.linalg import spsolve
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"E-0038"


def module(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ex=module("mt65_exits",OLD/"exits.py")


class Conductance(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(18,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        s=2*self.net(x).squeeze(-1).tanh()
        return s-s.mean() if len(s) else s


def log_partition(q,a,b,s):
    if q==1:
        return s.sum()*0
    w=s.exp()
    idx=torch.cat((a*q+a,b*q+b,a*q+b,b*q+a))
    flat=s.new_zeros(q*q).index_add(0,idx,torch.cat((w,w,-w,-w)))
    sign,value=torch.linalg.slogdet(flat.reshape(q,q)[:-1,:-1])
    if float(sign.detach())<=0:
        raise ValueError("Nonpositive weighted tree minor")
    return value


def currents(q,a,b,w,source,target):
    if source==target:
        raise ValueError("Different terminals required")
    g=coo_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(q,q)).tocsr()
    lap=diags(np.asarray(g.sum(1)).ravel())-g
    keep=np.arange(q)!=target
    v=np.zeros(q)
    v[keep]=spsolve(lap[keep][:,keep].tocsc(),(np.arange(q)[keep]==source).astype(float))
    out=w*np.where(a==source,v[a]-v[b],np.where(b==source,v[b]-v[a],0))
    if abs(out.sum()-1)>1.e-7 or out.min(initial=0)<-1.e-7:
        raise ValueError("Invalid source current")
    return np.maximum(out,0.)


class Wilson:
    def __init__(self,q,a,b,w):
        self.q=q
        neighbors=[[] for _ in range(q)]
        for i,(u,v,c) in enumerate(zip(a,b,w)):
            if u!=v:
                neighbors[u].append((int(v),i,c))
                neighbors[v].append((int(u),i,c))
        self.arcs=[]
        for row in neighbors:
            cum=np.cumsum([v[2] for v in row],dtype=float)
            self.arcs.append((row,cum/cum[-1] if len(cum) else cum))

    def draw(self,rng):
        in_tree=np.zeros(self.q,bool)
        in_tree[-1]=True
        dest=np.empty(self.q,int); edge=np.empty(self.q,int)
        chosen=[]
        for start in range(self.q-1):
            u=start
            while not in_tree[u]:
                row,p=self.arcs[u]
                v,i,_=row[int(np.searchsorted(p,rng.random(),side="right"))]
                dest[u],edge[u]=v,i
                u=v
            u=start
            while not in_tree[u]:
                in_tree[u]=True
                chosen.append(edge[u])
                u=dest[u]
        return np.asarray(chosen,int)


def design(f,cells):
    h,w=cells.shape
    door=f.door
    if not len(door):
        return np.empty((0,18),np.float32)
    horizontal=f.b-f.a==2
    yy,xx=np.divmod(door,w)
    deg=ndimage.convolve(f.open.astype(np.int16),np.array([[0,1,0],[1,0,1],[0,1,0]]),
                         mode="constant",cval=0).ravel()
    a,b=deg[f.a],deg[f.b]
    sizes=np.bincount(f.labels[f.labels>=0],minlength=f.ncomp)
    sa,sb=np.log1p(sizes[f.edge_a])/6,np.log1p(sizes[f.edge_b])/6
    along=np.where(horizontal,np.minimum(xx,w-1-xx)/w,np.minimum(yy,h-1-yy)/h)
    cross=np.where(horizontal,np.minimum(yy,h-1-yy)/h,np.minimum(xx,w-1-xx)/w)
    base=[horizontal,along,cross,np.minimum(a,b)/4,np.maximum(a,b)/4,
          np.minimum(sa,sb),np.maximum(sa,sb),np.full(len(door),f.hypothesized.mean())]
    padded=np.pad(cells,3,constant_values=ord("#"))
    for dx,dy in ((2,0),(0,2),(1,1),(3,1),(1,3)):
        offsets={(sy*dy,sx*dx) for sy in (-1,1) for sx in (-1,1)}
        vals=np.stack([padded[yy+3+np.where(horizontal,v,u),xx+3+np.where(horizontal,u,v)] for v,u in sorted(offsets)])
        base.extend(((vals==ord("#")).mean(0),(vals==ord("?")).mean(0)))
    return np.column_stack(base).astype(np.float32)


def layout(memory,goal):
    h,w=len(memory),len(memory[0])
    cells=np.frombuffer("".join(memory).encode(),np.uint8).reshape(h,w).copy()
    cells.ravel()[goal]=ord("B")
    opts={}
    for px in (0,1):
        for py in (0,1):
            for frame in (0,1):
                fit=ex.candidate(cells,px,py,frame)
                if fit is not None:
                    opts.setdefault(fit[0].tobytes(),(fit,frame))
    if len(opts)!=1:
        return None,("ambiguous" if opts else "incompatible")
    (nodes,doors,evidence),frame=next(iter(opts.values()))
    f=ex.Forest(cells,nodes,doors,evidence,frame)
    if f.cyclic: return None,"cycle"
    if not f.connected: return None,"disconnected"
    if f.ncomp>512: return None,"oversize"
    f.features=design(f,cells)
    f.stations=[np.flatnonzero(cells.ravel()==ord(k)) for k in "FR"]
    f.seed=int.from_bytes(hashlib.sha256(np.asarray([h,w],dtype="<i4").tobytes()+cells.tobytes()).digest()[:8],"little")
    return f,"tree"


def physical_graph(road):
    h,w=road.shape
    idx=np.arange(h*w).reshape(h,w)
    hmask=road[:,:-1]&road[:,1:]
    vmask=road[:-1]&road[1:]
    a=np.r_[idx[:,:-1][hmask],idx[:-1][vmask]]
    b=np.r_[idx[:,1:][hmask],idx[1:][vmask]]
    return ex.graph(h*w,a,b)


def first_move(pred,pos,target,w):
    if pos==target: return -1
    node=target
    while pred[node]!=pos:
        node=int(pred[node])
        if node<0: raise ValueError("Unreachable target")
    return {-w:0,1:1,w:2,-1:3}[node-pos]


class Belief:
    def __init__(self,f,model,uniform):
        self.f=f
        with torch.no_grad():
            self.w=np.ones(len(f.door)) if uniform else model(torch.from_numpy(f.features)).double().exp().numpy()
        self.source=lru_cache(maxsize=32)(lambda s,t:currents(f.ncomp,f.edge_a,f.edge_b,self.w,s,t))
        self.internal=lru_cache(maxsize=24)(f.inside)
        self.samples=None
        self.distances=lru_cache(maxsize=12)(self._distances)

    def _distances(self,pos):
        f=self.f
        if self.samples is None:
            rng=np.random.default_rng(f.seed)
            gen=Wilson(f.ncomp,f.edge_a,f.edge_b,self.w)
            self.samples=[]
            for _ in range(8):
                road=f.open.copy()
                road.ravel()[f.door[gen.draw(rng)]]=True
                self.samples.append(physical_graph(road))
        return [dijkstra(g,indices=pos,unweighted=True,return_predecessors=True) for g in self.samples]

    def mass(self,pos,target,readings,sensors):
        f=self.f; w=f.shape[1]
        sc,tc=f.labels[[pos,target]]
        if min(sc,tc)<0 or pos==target: return None
        distance,first=self.internal(pos)
        m=np.zeros(4)
        if sc==tc:
            m[first[target]]=1.
            return m,True,0
        flow=self.source(sc,tc)
        for i in np.flatnonzero(flow>1.e-12):
            anchor=f.a[i] if f.edge_a[i]==sc else f.b[i]
            if anchor==pos or anchor not in distance: return None
            m[first[anchor]]+=flow[i]
        if abs(m.sum()-1)>1e-7: raise ArithmeticError("Lost first-step current")
        n=0
        if sensors:
            votes=np.zeros(4)
            for d,p in self.distances(pos):
                rounded=tuple(int(min(d[s])) if len(s) else None for s in f.stations)
                if rounded==readings:
                    votes[first_move(p,pos,target,w)]+=1
                    n+=1
            m=(2*m+votes)/(2+n)
        return m,False,n
