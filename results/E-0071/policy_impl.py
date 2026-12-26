"""Physical policy using a joint conditional likelihood of public landmark addresses."""
import ctypes
import hashlib
from collections import deque
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from policy import MOVES, BlindView
import base56 as old
from proposals import encode,generate

dll=ctypes.CDLL(str(Path(__file__).with_name("placement.dll")))
P=ctypes.c_void_p;I=ctypes.c_int
dll.fix71.argtypes=[P,P,I,I,I];dll.fix71.restype=I
dll.law71.argtypes=[P,I,I,I,P,P,I,P,I,P,P,P,P];dll.law71.restype=I

def layout(v):
    h,w=len(v.memory),len(v.memory[0]);x,y=v.position;pos=y*w+x;goal=(y+v.dy)*w+x+v.dx
    chars=np.frombuffer("".join(v.memory).encode("ascii"),np.uint8).reshape(h,w)
    fs=np.flatnonzero(chars==ord("F"));rs=np.flatnonzero(chars==ord("R"))
    sites=np.ascontiguousarray(np.r_[goal,fs,rs],np.int32)
    types=np.ascontiguousarray(np.repeat([0,1,2],[1,len(fs),len(rs)]),np.int32)
    return chars,pos,sites,types

def centers(v,chars,pos,sites):
    h,w=chars.shape;x,y=v.position
    complete=ndimage.maximum_filter((chars==ord("?")).astype(np.uint8),size=3,mode="constant",cval=0)==0
    road=(chars!=ord("?")) & (chars!=ord("#"))
    dist={pos:0};q=deque([pos])
    while q:
        p=q.popleft();x,y=p%w,p//w
        for mv in MOVES:
            dx,dy=mv.value;xx,yy=x+dx,y+dy;t=yy*w+xx
            if (0<=xx<w and 0<=yy<h and complete[yy,xx] and road[yy,xx] and road[yy,x] and road[y,xx]
                and t not in dist):
                dist[t]=dist[p]+1;q.append(t)
    excluded=set(sites.tolist())
    all_starts=sorted((p for p in dist if p not in excluded),key=lambda p:(dist[p],p%w,p//w))
    if v.last_move is None:picks=[pos] if pos in all_starts else []
    else:picks=[all_starts[i] for i in np.linspace(0,len(all_starts)-1,min(4,len(all_starts)),dtype=int)]
    return dist,all_starts,np.ascontiguousarray(picks,np.int32)

def analyze(board,pos,sites,types,starts):
    road=np.ascontiguousarray(board,np.uint8);h,w=road.shape;m=len(sites);k=len(starts)
    starts=np.ascontiguousarray(starts,np.int32)
    prob=np.empty((k,m,m),np.float64);facts=np.empty((k,7),np.float64)
    masks=np.empty(m,np.int32);readings=np.empty(2,np.int32)
    ok=dll.law71(road.ctypes.data,w,h,pos,sites.ctypes.data,types.ctypes.data,m,starts.ctypes.data,k,
                 prob.ctypes.data,facts.ctypes.data,masks.ctypes.data,readings.ctypes.data)
    if not ok:return None
    return prob,facts,masks,readings

def prior(types):
    f=np.flatnonzero(types==1);r=np.flatnonzero(types==2);pf=.63 if len(f) else 0;pr=.63 if len(r) else 0
    m=len(types);p=np.zeros((m,m));p[0,0]=(1-pf)*(1-pr)
    if len(f):p[f,0]=pf*(1-pr)/len(f)
    if len(r):p[r,0]=pr*(1-pf)/len(r)
    if len(f) and len(r):
        total=.5*pf*pr/(len(f)*len(r));p[np.ix_(f,r)]=p[np.ix_(r,f)]=total
    return p

def candidates(v,pub,s,chars,pos,sites,types,starts):
    if not len(starts):return []
    eq=old.equalities(v,s).all(1);ids=np.flatnonzero(eq)
    ids=ids[np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)]
    hard=np.ascontiguousarray(np.where(pub[0]==0,0,np.where(pub[1]>0,1,2)),np.uint8)
    expected=[-1 if a is None else a for a in (v.fuel_distance,v.repair_distance)]
    seen=set();result=[]
    for panel in [*s.boards[ids],hard!=2]:
        g=np.array(panel,dtype=np.uint8,copy=True,order="C")
        if not dll.fix71(g.ctypes.data,hard.ctypes.data,g.shape[1],g.shape[0],pos):continue
        word=g.tobytes()
        if word in seen:continue
        seen.add(word)
        if not np.all(g[hard==1]) or np.any(g[hard==2]):raise AssertionError("Public road or wall was changed")
        law=analyze(g,pos,sites,types,starts)
        if law is not None and law[3].tolist()==expected:result.append((*law,hashlib.sha256(word).hexdigest()))
    return result

def recovered(mode,laws,visited,types):
    m=len(types)
    if not laws:return None
    prob=np.stack([z[0] for z in laws]);facts=np.stack([z[1] for z in laws])
    valid=(facts[:,:,0]>0)&(facts[:,:,4]>=10)
    lb=np.full(valid.shape,-np.inf);lb[valid]=np.log(facts[:,:,0][valid])
    if mode=="full":lw=lb+facts[:,:,1]
    elif mode=="uniform":lw=np.zeros_like(lb)
    elif mode=="noB":lw=np.where(facts[:,:,4]>=10,facts[:,:,1],-np.inf)
    elif mode=="density":lw=lb+facts[:,:,1]-facts[:,:,2]
    else:raise ValueError(mode)
    ok=np.isfinite(lw);active=ok.any()
    w=np.exp(lw-np.max(lw[ok])) if active else np.ones_like(lw)
    w/=w.sum()
    first=prob.sum(-1)
    second=(prob*visited[None,None,:,None]).sum(-2)
    nxt=(1-visited)*(first+second)
    nxt[:,:,0]+=np.sum(visited*second,axis=-1)
    f=np.einsum("ws,wsi->i",w,first);target=np.einsum("ws,wsi->i",w,nxt)
    votes=np.zeros((8,3))
    for world,law in enumerate(laws):
        mask=(law[2][:,None] & (1<<np.arange(8)))!=0
        advice=mask/np.maximum(mask.sum(-1,keepdims=True),1)
        mass=w[world]@nxt[world]
        for k in range(3):votes[:,k]+=(mass[types==k,None]*advice[types==k]).sum(0)
    return dict(first=f,current=target,votes=votes,weights=w,positive=int(ok.sum()),fallback=not active,
                order=np.einsum("ws,wsij->ij",w,prob),ess=1/(w**2).sum(),world_ess=1/(w.sum(1)**2).sum(),
                max_weight=w.max(),max_world=w.sum(1).max())

def channels(z):
    if z is None:return np.zeros((8,6),np.float32)
    v=z["votes"];score=v.sum(1)
    return np.column_stack((score,score-score.max(),v,np.ones(8))).astype(np.float32)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=old.Model().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(64,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("gain",torch.tensor(1.))
    def forward(self,x,b):
        return b+.5*x[...,59]+self.gain*1.2*torch.tanh(self.head(x).squeeze(-1))*x[...,63]

class Policy:
    def __init__(self,net,mode="full"):
        self.net=net;self.base=old.Policy(net.base);self.mode=mode
    @torch.inference_mode()
    def inputs(self,v,details=False):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        x,b,_,t=self.base.guard.inputs(v);pub=encode(v);maps=generate(self.net.base.generator,pub)
        s=old.search(v,pub,maps,t,keep=True)
        if s.stats[3]==old.NO:raise RuntimeError("Inconsistent native readings")
        old_features,_,_=old.panel_features(v,s,"joint")
        base=self.net.base(*(torch.from_numpy(a) for a in (x,b,old_features))).numpy()
        if self.mode=="base" and not details:return np.column_stack((x,channels(None))).astype(np.float32),base,(False,False,0)
        chars,pos,sites,types=layout(v);dist,cs,starts=centers(v,chars,pos,sites)
        evidence=np.array([.65*int(p in dist) if i else 0. for i,p in enumerate(sites)])
        exact={pos}
        if v.moved and v.last_move is not None:
            dx,dy=v.last_move.value;exact.add(pos-dx-chars.shape[1]*dy)
        evidence[np.isin(sites,list(exact))&(types>0)]=1.
        laws=candidates(v,pub,s,chars,pos,sites,types,starts)
        modes=("full","uniform","noB","density") if details else (self.mode,)
        results={mode:recovered(mode,laws,evidence,types) for mode in modes}
        z=results[self.mode]
        if z is not None:
            legal=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]) for dx,dy in (m.value for m in MOVES)])
            if legal.any():base=np.where(legal,np.where(b<-999,-2.,base-base[legal].max()),-10000.).astype(np.float32)
        features=np.column_stack((x,channels(z))).astype(np.float32)
        if details:return features,base,dict(sites=sites,types=types,starts=starts,possible=cs,laws=laws,results=results)
        return features,base,(z is not None,z is not None and z["fallback"],len(laws))
    @torch.inference_mode()
    def __call__(self,v):
        x,b,_=self.inputs(v);return MOVES[self.net(torch.from_numpy(x),torch.from_numpy(b)).argmax().item()]
def load_policy(weights_path):
    net=Model();net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return lru_cache(maxsize=256)(Policy(net.eval()))
