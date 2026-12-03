"""E51 actor. The only varying deployment input is the current public BlindView."""
import ctypes
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
import maps_base as e44
from guard_base import GuardedPolicy
from policy import MOVES,OFFSETS,BlindView

LIB=ctypes.CDLL(str(Path(__file__).with_name("plans.dll")))
PTR=ctypes.c_void_p
LIB.requirements.argtypes=[PTR,PTR,*([ctypes.c_int]*4),PTR,ctypes.c_int,PTR,ctypes.c_int,PTR,ctypes.c_int,PTR]
LIB.requirements.restype=None
LIB.optimistic.argtypes=[PTR,ctypes.c_int,ctypes.c_int,ctypes.c_int,PTR]
LIB.optimistic.restype=None
REP=np.array([3,9,18,42,90])
FUEL,HEALTH,PARITY=np.meshgrid(REP,REP,[0,1],indexing="ij")
N_RESOURCE=18
N_FEATURE=25
MIXED=np.random.default_rng(51012)
PERMS=np.stack([np.arange(8),MIXED.permutation(8),MIXED.permutation(8)],axis=1)
del MIXED


def resources(v,f):
    x,y=v.position;h,w=f.shape[1:]
    known=f[0].astype(bool)
    road=f[1].astype(bool)
    def service(k):
        ids=np.argwhere(f[k]>0)
        if not len(ids): return 0.,0.,0.
        region=np.pad(known,1,constant_values=True)
        centers=np.ones(known.shape,bool)
        for jj in range(3):
            for ii in range(3): centers &= region[jj:jj+h,ii:ii+w]
        near=np.maximum(np.abs(ids[:,0]-y),np.abs(ids[:,1]-x)).min()
        return np.log1p(len(ids))/3.,float(centers[ids[:,0],ids[:,1]].any()),min(1.,near/40)
    def reading(r): return -1. if r is None else min(2.,r/32)
    last=(0,0) if v.last_move is None else v.last_move.value
    px,py=x-last[0],y-last[1]
    prev=v.memory[py][px] if v.moved and 0<=px<w and 0<=py<h else "."
    arr=[known.mean(),np.log1p(known.sum())/8,road.sum()/max(1,known.sum()),
         min(2.,max(abs(v.dx),abs(v.dy))/40),reading(v.fuel_distance),reading(v.repair_distance),
         *service(3),*service(4),v.memory[y][x]=="F",v.memory[y][x]=="R",prev=="F",prev=="R",
         v.last_move is None,v.moved is False]
    return np.array(arr,np.float32)


def legal_actions(v):
    mask=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx])
                   for dx,dy in OFFSETS])
    if not mask.any(): mask[0]=True
    return mask


def candidates(v,guard):
    x,b,_,original=guard.inputs(v)
    with torch.inference_mode(): base=guard.net(torch.from_numpy(x),torch.from_numpy(b)).numpy()
    width=len(v.memory[0]);px,py=v.position
    start=py*width+px;goal=(py+v.dy)*width+px+v.dx
    geo=guard.route.geometry(v.memory,goal)
    _,_,locations,kinds=geo[:4]
    roads=np.ascontiguousarray(np.frombuffer("".join(v.memory).encode("ascii"),np.uint8)!=ord("#"),np.uint8)
    dist=np.empty(roads.size,np.int32)
    LIB.optimistic(roads.ctypes.data,width,len(v.memory),start,dist.ctypes.data)
    sites=[goal];sitekind=[0]
    for k in (1,2):
        group=np.flatnonzero(kinds==k)
        indices=sorted(group,key=lambda i:(dist[locations[i]] if dist[locations[i]]>=0 else 10**8,locations[i]))
        preferred=[i for i in indices if locations[i]==original]
        others=[i for i in indices if locations[i]!=original]
        picked=(preferred+others)[:3]
        sites.extend(sorted(int(locations[i]) for i in picked));sitekind.extend([k]*len(picked))
    sites=np.asarray(sites,np.int32);sitekind=np.asarray(sitekind,np.int32)
    orders=[(0,-1,-1)]
    for i in range(1,len(sites)):
        if sites[i]==start: continue
        orders.append((i,0,-1))
        orders.extend((i,j,0) for j in range(1,len(sites)) if sitekind[j]!=sitekind[i])
    return sites,sitekind,np.asarray(orders,np.int32),int(original),base,geo[4]


def map_indices(v,d):
    actual=np.array([-1 if val is None else val for val in (v.fuel_distance,v.repair_distance)])
    delta=np.where((d[:,1:3]<0)!=(actual<0),12,np.minimum(12,np.abs(d[:,1:3]-actual)))
    exact=(delta==0).all(1)
    w=exact.astype(float) if exact.any() else np.exp(-.5*delta.sum(1))
    w/=w.sum()
    return np.searchsorted(w.cumsum(),(np.arange(8)+.5)/8).clip(max=7).astype(np.int32)


def requirements(v,pub,maps,sites,orders,selector):
    roads=np.ascontiguousarray(maps,np.uint8)
    kind=np.ascontiguousarray(pub[3]+2*pub[4],np.uint8)
    sel=np.ascontiguousarray(selector,np.int32)
    h,w=kind.shape;x,y=v.position
    out=np.empty((len(sel),len(orders),8,6),np.int16)
    LIB.requirements(roads.ctypes.data,kind.ctypes.data,w,h,len(roads),y*w+x,sites.ctypes.data,
                     len(sites),orders.ctypes.data,len(orders),sel.ctypes.data,len(sel),out.ctypes.data)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.e44=e44.Model()
        self.reserve=nn.Sequential(nn.Linear(N_RESOURCE,32),nn.ReLU(),nn.Linear(32,50))
        self.plan=nn.Sequential(nn.Linear(N_FEATURE,32),nn.ReLU(),nn.Linear(32,1))
        self.turn=nn.Sequential(nn.Linear(N_FEATURE,32),nn.ReLU(),nn.Linear(32,1))
        for layer in (self.reserve,self.plan,self.turn):
            nn.init.zeros_(layer[-1].weight);nn.init.zeros_(layer[-1].bias)
        self.register_buffer("gain",torch.tensor(0.))

    def scores(self,z):
        # z is [...,plan,action,feature]. A padded plan has no legal action.
        allowed=z[...,0]>.5
        route_prior=3.8*z[...,1]+.45*z[...,2]+.85*z[...,4]-.95*z[...,5]+1.25*z[...,9]-.08*z[...,13]
        route_prior=route_prior.masked_fill(~allowed,-1e4)
        ix=route_prior.argmax(-1)
        features=z.gather(-2,ix[...,None,None].expand(*ix.shape,1,z.shape[-1])).squeeze(-2)
        route=route_prior.amax(-1)+self.gain*3*torch.tanh(self.plan(features).squeeze(-1))
        route=route.masked_fill(~allowed.any(-1),-1e4)
        physical=(2.2*z[...,1]+.4*z[...,2]+.6*z[...,4]-2.1*z[...,6]-.5*z[...,7]
                  +1.25*z[...,10]+.12*z[...,18]-.38*z[...,19]+.16*z[...,20]
                  +self.gain*3*torch.tanh(self.turn(z).squeeze(-1)))
        return route,physical.masked_fill(~allowed,-1e4)


def tails(prob):
    # Table of joint survival masses for each actual integer threshold and parity.
    threshold=np.arange(102)
    enough=(REP[None,:]>=threshold[:,None]).astype(np.float32)
    p=prob.reshape(5,5,2)
    return [enough @ p[:,:,parity] @ enough.T for parity in range(2)]


def chance(req,tail):
    return (req[...,0]>=0)*(tail[0][req[...,1],req[...,2]]+tail[1][req[...,1],req[...,3]])


@dataclass
class Prepared:
    z:np.ndarray
    plans:np.ndarray
    sites:np.ndarray
    original:int
    pinned:int
    no_path:bool
    original_at_start:bool


class Policy:
    def __init__(self,net,mode="joint"):
        self.net=net
        self.mode=mode
        self.guard=GuardedPolicy(net.e44.legacy)

    @torch.inference_mode()
    def prepare(self,v,diagnosis=False):
        if type(v) is not BlindView: raise TypeError("expected BlindView")
        pub=e44.encode(v);x,y=v.position;h,w=pub.shape[1:]
        sites,kinds,orders,original,old,seen=candidates(v,self.guard)
        mask=legal_actions(v)
        pred=self.net.reserve(torch.from_numpy(resources(v,pub))).softmax(-1).numpy()
        panel=e44.generate(self.net.e44.generator,pub)
        ds,_=e44.queries(v,int(sites[0]),pub,panel)
        idx=map_indices(v,ds)
        maps=np.concatenate([panel,(~((pub[0]>0)&(pub[1]==0)))[None]])
        selection=np.broadcast_to(idx[:,None],(8,3)) if self.mode!="mixed" else idx[PERMS]
        sel=np.concatenate([selection,np.full((1,3),8,np.int32)])
        req=requirements(v,pub,maps,sites,orders,sel)
        ok=chance(req,tails(pred))
        reach=req[...,0]>=0
        length=np.maximum(req[...,0],0)
        expected=length[:8].sum(0)/np.maximum(1,reach[:8].sum(0))
        op=np.where(reach[-1],length[-1],4096.)
        gap=np.clip(op-op.min(-1,keepdims=True),0,8)
        # Conditional shortest distance in the optimistic world is useful even if no sampled world connects B.
        risklen=np.where(reach[:8],length[:8],4096).min(0)
        sampled_gap=np.clip(risklen-risklen.min(-1,keepdims=True),0,8)
        first=orders[:,0];last=orders[:,1]
        fixed=original if original in sites and original!=y*w+x else sites[0]
        default=sites[first]==fixed
        pinned=int(np.flatnonzero(sites==fixed)[0])
        rev=np.array([v.moved and v.last_move and tuple(-i for i in v.last_move.value)==m.value for m in MOVES],bool)
        reveal=np.array([sum(row[max(0,x+dx-1):min(w,x+dx+2)].count("?") for row in
                             v.memory[max(0,y+dy-1):min(h,y+dy+2)])/5 for dx,dy in OFFSETS])
        tx=(sites[first]%w-x)[:,None];ty=(sites[first]//w-y)[:,None]
        dot=(tx*OFFSETS[:,0]+ty*OFFSETS[:,1])/np.maximum(1,np.maximum(abs(tx),abs(ty)))
        old=np.clip(old-old.max(),-5,0)
        def col(a):return np.asarray(a).reshape(-1,1)
        features=[mask,ok[:8].mean(0),reach[:8].mean(0),np.minimum(expected/40,4),
            ok[-1],np.minimum(op/25,4),gap,sampled_gap/4,req[:8,...,5].mean(0),
            col(default),col(default)*old,col(kinds[first]==1),col(kinds[first]==2),col(last>0),
            col((last>=0)&(kinds[np.maximum(last,0)]==1)),col((last>=0)&(kinds[np.maximum(last,0)]==2)),
            seen[1],seen[2],reveal,rev,dot,float(pub[0].mean()),ok[:8].std(0),
            float((ds[:,1]==(-1 if v.fuel_distance is None else v.fuel_distance)).mean()),
            float((ds[:,2]==(-1 if v.repair_distance is None else v.repair_distance)).mean())]
        z=np.stack(np.broadcast_arrays(*features),axis=-1).astype(np.float32)
        if self.mode=="pinned": z[~default,:,0]=0
        prepared=Prepared(z,orders,sites,original,pinned,not bool(reach[:8,:,mask].any()),original==y*w+x)
        if diagnosis:return prepared,req,ok,pred
        return prepared

    @torch.inference_mode()
    def __call__(self,v):
        p=self.prepare(v);route,act=self.net.scores(torch.from_numpy(p.z))
        return MOVES[int(act[int(route.argmax())].argmax())]


def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
