"""Physical command chosen afresh from a BlindView and a fixed scenario panel."""
import ctypes
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from policy import MOVES, BlindView
import base56 as base
from proposals import encode, generate

lib=ctypes.CDLL(str(Path(__file__).with_name("options.dll")))
P=ctypes.c_void_p
I=ctypes.c_int
lib.options82.argtypes=[P,P,I,I,I,I,I,P,I,I,I,P,P,P]
lib.options82.restype=None
RESERVES=np.asarray([(f,h,p) for f,h in ((10,30),(30,6),(26,16),(70,45)) for p in (0,1)],np.int32)
PAIRS=np.asarray([(x,y) for x in range(8) for y in range(x+1,8)],int)
MODES=("long","open","short")
ANG=np.array([0,2,4,6,1,3,5,7])

def local_legal(v):
    return np.array(["#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]) for dx,dy in (m.value for m in MOVES)])

def public_key(v):
    bits=sum((v.window[dy][dx]!="#")<<(dy*3+dx) for dy in range(3) for dx in range(3))
    return (v.position[0]+v.position[1]*len(v.memory[0]),bits,
            -1 if v.fuel_distance is None else v.fuel_distance,-1 if v.repair_distance is None else v.repair_distance,
            -1 if v.last_move is None else MOVES.index(v.last_move),int(bool(v.moved)))

def steer(v,intent,previous):
    scores=[]
    x,y=v.position
    for a in np.flatnonzero(local_legal(v)):
        dx,dy=MOVES[a].value
        arc=abs(int(ANG[a]-ANG[intent]))
        scores.append((int((x+dx,y+dy)==previous)*100+10*min(arc,8-arc),int(a)))
    return min(scores)[1] if scores else intent

def table(boards,kinds,pos,goal,reserves,pre,post):
    grids=np.ascontiguousarray(boards,np.uint8)
    kind=np.ascontiguousarray(kinds,np.uint8)
    reserves=np.ascontiguousarray(reserves,np.int32)
    nw,h,w=grids.shape
    u=np.empty((nw,len(reserves),8,8),np.float32)
    keys=np.empty((nw,8,6),np.int32)
    paths=np.empty(u.shape,np.uint32)
    lib.options82(grids.ctypes.data,kind.ctypes.data,nw,w,h,pos,goal,reserves.ctypes.data,len(reserves),pre,post,
                  u.ctypes.data,keys.ctypes.data,paths.ctypes.data)
    return u,keys,paths

def reduce_tree(u,keys):
    nw,nr=u.shape[:2]
    common=u.mean(axis=(0,1),dtype=np.float64)
    one=common.argmax(-1)
    opened=common[np.arange(8),one]
    cond=opened.copy()
    upper=u.max(-1).mean(axis=(0,1),dtype=np.float64)
    rules=[];extra=[];group_counts=[];fraction=[]
    mean=u.mean(axis=1,dtype=np.float64)/nw
    for a in range(8):
        ks=[tuple(t) for t in keys[:,a].tolist()]
        groups=list(dict.fromkeys(ks))
        sums=np.zeros((len(groups),8))
        for k,key in enumerate(ks):sums[groups.index(key)]+=mean[k,a]
        vals=np.maximum(sums[:,PAIRS[:,0]],sums[:,PAIRS[:,1]]).sum(0)-.03
        j=int(np.argmax(vals))
        use=vals[j]>opened[a]+1e-10
        choices=np.where(sums[:,PAIRS[j,0]]>=sums[:,PAIRS[j,1]],PAIRS[j,0],PAIRS[j,1]) if use else np.full(len(groups),one[a])
        if use:cond[a]=vals[j]
        rules.append(dict(zip(groups,map(int,choices))))
        fraction.append(sum(rules[-1][k]!=one[a] for k in ks)/nw)
        extra.append(int(use));group_counts.append(len(groups))
    assert np.all(opened<=cond+1e-5) and np.all(cond<=upper+1e-5)
    return SimpleNamespace(opened=opened,cond=cond,upper=upper,one=one,rules=rules,extra=extra,groups=group_counts,fraction=fraction)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=base.Model().requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(124,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("bias",torch.tensor(0.))
        self.register_buffer("cap",torch.tensor(6))
    def forward(self,x):
        return -.08+.12*x[...,116].clamp(0,1.5)+1.2*torch.tanh(self.head(x).squeeze(-1))+self.bias

class Policy:
    def __init__(self,net,mode="long"):
        self.net=net;self.guard=base.Policy(net.base).guard;self.mode=mode
    @torch.inference_mode()
    def features(self,v,modes=None,details=False):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        modes=modes or (self.mode,)
        x,b,_,target=self.guard.inputs(v);pub=encode(v)
        search=base.search(v,pub,generate(self.net.base.generator,pub),target,keep=True)
        if search.stats[3]==base.NO:raise RuntimeError("native readings inconsistent")
        f,_,_=base.panel_features(v,search,"joint")
        baseline=self.net.base(*(torch.from_numpy(a) for a in (x,b,f))).numpy()
        root=int(baseline.argmax())
        if modes==("base",):return root,{},None
        ids=np.flatnonzero(base.equalities(v,search).all(1))
        unique={}
        for i in ids:unique.setdefault(search.boards[i].tobytes(),int(i))
        ids=list(unique.values())
        n=len(ids);cap=int(self.net.cap)
        ids=[ids[i] for i in np.linspace(0,n-1,min(n,cap),dtype=int)]
        rr={};info={};legal=local_legal(v)
        if not ids or not legal.any():
            for mode in modes:rr[mode]=(root,np.zeros(124,np.float32))
            return root,rr,None
        boards=search.boards[ids];res=RESERVES.copy()
        if v.moved and v.window[1][1]=="F":res[:,0]=100
        if v.moved and v.window[1][1]=="R":res[:,1]=100
        y,xp=v.position[1],v.position[0];w=pub.shape[2];pos=y*w+xp;goal=(y+v.dy)*w+xp+v.dx
        for label in dict.fromkeys("short" if mode=="short" else "long" for mode in modes):
            pre,post=(1,1) if label=="short" else (3,5)
            u,keys,paths=table(boards,pub[3]+2*pub[4],pos,goal,res,pre,post)
            z=reduce_tree(u,keys)
            if details:z.u=u;z.keys=keys;z.paths=paths;z.boards=boards;z.res=res
            info[label]=z
        for mode in modes:
            z=info["short" if mode=="short" else "long"]
            chosen=z.opened if mode=="open" else z.cond
            a=int(np.where(legal,chosen,-np.inf).argmax())
            more=[chosen[a]-chosen[root],z.opened[a]-z.opened[root],chosen[a]-z.opened[a],1.,len(ids)/6,
                  0. if mode=="open" else z.fraction[a],.25 if mode=="short" else 1.,np.clip(baseline[a]-baseline[root],-5,5)]
            rr[mode]=(a,np.r_[x[a],x[root],more].astype(np.float32))
        return root,rr,info
    @torch.inference_mode()
    def __call__(self,v):
        b,opts,_=self.features(v)
        a,x=opts[self.mode]
        return MOVES[a if a!=b and self.net(torch.from_numpy(x)).item()>0 else b]

def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return lru_cache(maxsize=256)(Policy(net.eval()))
