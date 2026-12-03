"""Choose a movement by ranking ways a shortest path can leave the revealed area."""
import ctypes
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from global_atlas import HERE, features, parent
from composed import late_scores, correction


@lru_cache(1)
def kernel():
    library=ctypes.CDLL(str(HERE/"passage.dll"))
    fn=library.passages
    fn.argtypes=[np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS"),
                 np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS"),ctypes.c_int,
                 np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS"),
                 np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")]
    fn.restype=ctypes.c_int
    return fn


def candidates(image,state):
    for capacity in (256,2048,16384):
        meta=np.empty((capacity,6),np.int16);rows=np.empty((capacity,46),np.float32)
        n=kernel()(image,state,capacity,meta,rows)
        if n==-3:continue
        if n<0:raise ValueError(("passage input",n))
        return meta[:n],rows[:n]
    raise ValueError("unbounded candidate list")


def model():
    return nn.Sequential(nn.Linear(46,112),nn.LayerNorm(112),nn.SiLU(),
                         nn.Linear(112,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))


@lru_cache(1)
def trained():
    net=model()
    net.load_state_dict(torch.load(HERE/"passage.pt",map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)


@lru_cache(4096)
@torch.inference_mode()
def votes(v,pair):
    meta,x=candidates(*features(v,pair))
    peak=np.zeros((8,2));total=np.zeros_like(peak)
    if not len(x):return peak,total
    mass=trained()(torch.from_numpy(x)).sigmoid().numpy().ravel()
    for k in range(2):
        section=meta[:,0]==k
        # A fully known route of exactly the gauge length proves its first moves descend.
        proof=np.bitwise_or.reduce(meta[section & (meta[:,5]==1),4],initial=0)
        for a in range(8):
            chosen=section & ((meta[:,4] & (1<<a))!=0)
            if not chosen.any():continue
            peak[a,k]=mass[chosen].max()
            total[a,k]=mass[chosen].sum()
            if proof:peak[a,k]=total[a,k]=float(bool(proof&(1<<a)))
    total/=np.maximum(total.max(0),1.e-6)
    return peak,total


def options():
    return [(0.,0,0)]+[(gain,limit,method) for limit in (3,10,99)
                        for gain,method in ((.8,0),(2.2,1),(3.5,2),(5.,3))]


def scores(v,pair,config):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair)
    gain,limit,method=config
    stock=np.array([v.fuel,2*v.health-1])
    gauge=np.array([v.fuel_distance,v.repair_distance])
    legal=q>-1.e5
    slack=stock-gauge
    if not gain or slack.min()>limit or legal.sum()<2:return q,False
    top,total=votes(v,pair)
    pr=-slack/5+.8*np.clip((stock[::-1]-2*gauge-gauge[::-1])/8,-3,3)
    pr[gauge==0]=-100
    weights=np.exp(np.clip(pr-pr.max(),-30,0));weights/=weights.sum()
    if method==2:weights=np.eye(2)[int(np.argmin(np.where(gauge>0,slack,999)))]
    if method==3 and max(v.fuel,v.health)<90:
        # Starting with low integrity typically means the generator placed R first.
        k=int((2*v.health-v.fuel)<26)
        weights=.55*weights+.45*np.eye(2)[k]
    mix=(.75*top+.25*total if method==0 else .45*top+.55*total)@weights
    base=(q-q[legal].max())/max(.35,float(q[legal].std()))
    return np.where(legal,base+gain*mix,-1.e6),False
