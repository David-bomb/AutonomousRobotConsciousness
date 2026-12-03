"""E90. Reweight conditional roads while holding every individual target's marginal mass fixed."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from policy import MOVES, BlindView
import placement71 as prev
from placement71 import Model

lib=ctypes.CDLL(str(Path(__file__).with_name("admit.dll")))
P=ctypes.c_void_p
I=ctypes.c_int
lib.admit90.argtypes=[P,I,I,P,P,I,P,I,I,P,P,P]
lib.admit90.restype=I
MODES=("old","fixed","free","start","admit")

def rule(board,sites,types,starts,cap=12,detail=False):
    g=np.ascontiguousarray(board,np.uint8);h,w=g.shape
    sites,types,starts=[np.ascontiguousarray(z,np.int32) for z in (sites,types,starts)]
    shape=(len(starts),len(sites),len(sites))
    mass=np.empty(len(starts),np.float64);flags=np.empty(shape,np.int32)
    attrs=np.full((*shape,8),-1,np.int32) if detail else None
    ok=lib.admit90(g.ctypes.data,w,h,sites.ctypes.data,types.ctypes.data,len(sites),starts.ctypes.data,len(starts),cap,
                   mass.ctypes.data,flags.ctypes.data,attrs.ctypes.data if detail else None)
    if not ok:raise ValueError("Invalid connected scenario")
    return mass,flags,attrs
def world_targets(order,visited):
    first=order.sum(-1)
    second=(order*visited[None,None,:,None]).sum(-2)
    nxt=(1-visited)*(first+second)
    nxt[:,:,0]+=np.sum(visited*second,axis=-1)
    return nxt.sum(1)
def standardized(old,new):
    p=old.sum(0);q=new.sum(0)
    missing=(p>0)&(q==0)
    unit=np.divide(new,q,out=np.zeros_like(new),where=q>0)
    fixed=unit*p
    fixed[:,missing]=old[:,missing]
    return fixed,missing
def family_fields(world_targets,actions,types):
    marginal=world_targets.sum(0)
    directed=np.einsum("wt,wta->ta",world_targets,actions)
    unit=np.divide(directed,marginal[:,None],out=np.zeros_like(directed),where=marginal[:,None]>0)
    votes=np.stack([directed[types==k].sum(0) for k in range(3)],axis=-1)
    road=world_targets.sum(1)
    return dict(votes=votes,unit=unit,target=marginal,worlds=road,ess=1/np.square(road).sum())
def corrected(d,modes,details=False):
    laws=d["laws"];old=d["results"]["full"]
    if not laws:return {},None
    types=d["types"];prior=np.stack([z[0] for z in laws])*old["weights"][:,:,None,None]
    codes=np.stack([z[2] for z in laws])
    actions=(codes[:,:,None]&(1<<np.arange(8)))!=0
    actions=actions/np.maximum(1,actions.sum(-1,keepdims=True))
    origin=world_targets(prior,d["evidence"])
    pol={}
    if "old" in modes:
        pol["old"]=family_fields(origin,actions,types)
        pol["old"].update(votes=old["votes"],fallback=old["fallback"],missing=0.,n_missing=0)
    extra=None
    if any(m!="old" for m in modes):
        law=[rule(z[5],d["sites"],types,d["starts"]) for z in laws]
        pi=np.stack([v[0] for v in law]);flags=np.stack([v[1] for v in law]);allowed=flags==0
        for mode in modes:
            if mode=="old":continue
            corrected_orders=prior
            if mode!="admit":corrected_orders=corrected_orders*pi[:,:,None,None]
            if mode!="start":corrected_orders=corrected_orders*allowed
            total=corrected_orders.sum()
            fallback=old["fallback"] or total<=0
            raw=origin if fallback else world_targets(corrected_orders/total,d["evidence"])
            fixed,missing=standardized(origin,raw)
            z=family_fields(raw if mode=="free" else fixed,actions,types)
            z.update(fallback=bool(fallback),missing=float(origin[:,missing].sum()),n_missing=int(missing.sum()))
            if fallback:z["votes"]=old["votes"]
            pol[mode]=z
        if details:extra=dict(pi=pi,flags=flags,prior=prior,origin=origin,masks=codes,actions=actions)
    return pol,extra
class Policy:
    def __init__(self,net,mode="fixed"):
        if mode not in MODES:raise ValueError(mode)
        self.net=net;self.prev=prev.Policy(net,"full");self.mode=mode
    @torch.inference_mode()
    def inputs(self,v,details=False):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        if self.mode=="old" and not details:
            x,b,z=self.prev.inputs(v)
            return x,b,(z[0],z[1],0.,z[2])
        x,b,d=self.prev.inputs(v,True)
        outs,extra=corrected(d,MODES if details else (self.mode,),details)
        z=outs.get(self.mode)
        if z is not None:x=np.column_stack((x[:,:58],prev.channels(z))).astype(np.float32)
        if details:return x,b,dict(previous=d,modes=outs,raw=extra)
        return x,b,(z is not None,z is not None and z["fallback"],0. if z is None else z["missing"],len(d["laws"]))
    @torch.inference_mode()
    def __call__(self,v):
        x,b,_=self.inputs(v)
        return MOVES[self.net(torch.from_numpy(x),torch.from_numpy(b)).argmax().item()]
def load_policy(weights_path):
    net=Model();net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return lru_cache(maxsize=256)(Policy(net.eval()))
