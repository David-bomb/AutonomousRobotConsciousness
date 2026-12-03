"""Detect a completed repair from public stock bounds and choose a path to the next service."""
from functools import lru_cache
import numpy as np
import torch
from recovery_student import Recovery,rotate,action_map
from goal_model import HERE,observed_input
from composed import late_scores,correction
from global_atlas import parent


@lru_cache(64)
def initial_limit(w,h):
    tiers=((9,13,28,12),(11,14,38,9),(13,17,48,6),(15,18,58,4))
    upper=[min(d+25,min(27,(d+26)//2)+43+m,99) for lo,hi,d,m in tiers
           if lo<=w//2<=hi and lo<=h//2<=hi]
    return max(upper,default=99)


def active(v):
    return v.health>initial_limit(len(v.memory[0]),len(v.memory)) and v.fuel_distance>0


@lru_cache(1)
def trained():
    model=Recovery()
    model.load_state_dict(torch.load(HERE/"second-leg.pt",weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def prediction(v,pair):
    q=parent().adjust(v,pair)
    x,perm=observed_input(v,pair);base=np.empty(8,np.float32);base[perm]=np.clip(q-q.max(),-12,0)
    parts=[]
    for t in (0,2):
        mapping=action_map(t);turned=np.empty(8,np.float32);turned[mapping]=base
        parts.append(trained()(rotate(torch.from_numpy(x),t),torch.from_numpy(turned[None]))[0,mapping].numpy()[perm])
    return np.mean(parts,axis=0)


def options():
    return [(0.,0)]+[(gain,mode) for mode in (0,1,2) for gain in (.4,1.,2.4,5.)]


def scores(v,pair,params):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair);gain,mode=params;valid=q>-1e5
    if not gain or not active(v) or valid.sum()<2:return q,False
    pred=prediction(v,pair);own=q.argmax()
    if mode==1 and pred[own,0]>1.:return q,False
    delta=np.clip(pred-pred[valid].max(0),-8,0)
    weights=((.40,.45,.15),(.66,.21,.13),(.24,.16,.60))[mode]
    return np.where(valid,q+gain*(delta@np.asarray(weights)),-1e6),False
