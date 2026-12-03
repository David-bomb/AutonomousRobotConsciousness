"""Estimate opening actions by conditioning hypothetical mazes on the public starting stocks."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
import torch
from torch import nn
from global_atlas import HERE,parent
from composed import correction,late_scores


@lru_cache(1)
def library():
    lib=ct.CDLL(str(HERE/"initial_worlds.dll"))
    lib.read_paths.argtypes=[ct.c_char_p]
    assert lib.read_paths(os.fsencode(HERE/"paths.bin"))>0
    integer=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    lib.initial_worlds.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,integer,integer,
        ct.c_int,ct.c_int,ct.c_int,ct.c_uint,np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    lib.initial_worlds.restype=ct.c_int
    return lib


@lru_cache(1024)
def scenarios(v):
    assert v.last_move is None
    w=len(v.memory[0]);h=len(v.memory)
    sites=[y*w+x for kind in "FR" for y,row in enumerate(v.memory) for x,c in enumerate(row) if c==kind]
    x,y=v.position;goal=(y+v.dy)*w+x+v.dx
    out=np.empty((3,8,8),np.float64)
    n=library().initial_worlds("".join(v.memory).encode(),w,h,y*w+x,np.array([*sites,goal],np.int32),
        np.array([v.fuel_distance,v.repair_distance],np.int32),v.fuel,v.health,640,29112983,out)
    assert n>0 and np.isfinite(out).all()
    return out


def features(v,q,worlds):
    allowed=q>-1.e5
    rel=np.clip((q-q[allowed].max())/max(.35,float(q[allowed].std())),-7,0)
    sp=worlds.copy()
    sp[:,:,6]=np.log1p(sp[:,:,6])/6.5
    sp[:,:,7]=np.maximum(sp[:,:,7],-24)/10.
    common=[v.fuel/80,v.health/70,v.fuel_distance/40,v.repair_distance/40,
            (v.fuel-v.fuel_distance)/25,(2*v.health-v.repair_distance)/40]
    return np.c_[sp.transpose(1,0,2).reshape(8,-1),rel,np.tile(common,(8,1))].astype(np.float32)


def model():
    return nn.Sequential(nn.Linear(31,56),nn.LayerNorm(56),nn.SiLU(),nn.Linear(56,32),nn.SiLU(),nn.Linear(32,3))


@lru_cache(1)
def trained():
    obj=model()
    obj.load_state_dict(torch.load(HERE/"initial-scenarios.pt",weights_only=True,map_location="cpu"))
    return obj.eval().requires_grad_(False)


def options():
    return [(0.,0)]+[(gain,method) for method in range(4) for gain in (.6,1.8,4.)]


def scores(v,pair,config):
    final=late_scores(v,pair,1)
    if final is not None:return correction().adjust(v,pair,final,True),True
    q=parent().adjust(v,pair)
    gain,method=config
    ok=q>-1.e5
    if not gain or v.last_move is not None or ok.sum()<2:return q,False
    w=scenarios(v);x=features(v,q,w)
    if method<3:
        p=w[method]
        val=.30*p[:,0]+.25*p[:,1]+.23*p[:,2]+.22*p[:,3]
    else:
        with torch.inference_mode():
            z=trained()(torch.from_numpy(x)).sigmoid().numpy()
        val=.55*z[:,0]+.22*z[:,1]+.23*z[:,2]
    return np.where(ok,x[:,24]+gain*(val-val[ok].max()),-1.e6),False
