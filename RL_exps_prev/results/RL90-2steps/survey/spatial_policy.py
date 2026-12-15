"""Service-gradient policy with learned spatial evidence and a previous-step distance pair."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from policy import HERE,MOVES,prior,base,archive_scores
from spatial_model import SensorImage
from maze.grid import destination

@lru_cache(1)
def image_model():
    return SensorImage(HERE/os.environ.get("RL90_IMAGE_MODEL","spatial.pt"))

@lru_cache(1)
def joint_model():
    if os.environ.get("RL90_COUPLED")=="1":
        from path_model import lib,dictionary
        dictionary()
    else:
        lib=ct.CDLL(str(HERE/"joint_paths.dll"));lib.read_paths.argtypes=[ct.c_char_p]
        if lib.read_paths(os.fsencode(HERE/"paths.bin"))<=0:raise ValueError("Path dictionary unavailable")
    integer=np.ctypeslib.ndpointer(np.int32)
    lib.coupled.argtypes=[ct.c_char_p,*([ct.c_int]*4),integer,integer,integer,*([ct.c_int]*3),
                          np.ctypeslib.ndpointer(np.float64)]
    lib.coupled.restype=None
    return lib

@lru_cache(4096)
def joint_value(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    ux,uy=v.last_move.value if v.moved else (0,0)
    ids=prior.sites(v.memory,(x+v.dx,y+v.dy))[1:].copy()
    now=np.array([v.fuel_distance,v.repair_distance],dtype=np.int32)
    prev=np.array([-1 if z is None else z for z in pair],dtype=np.int32)
    out=np.zeros((8,2,6))
    joint_model().coupled("".join(v.memory).encode("ascii"),w,len(v.memory),p,p-ux-w*uy,ids,now,prev,
                          v.fuel,v.health,96,out)
    return out

@lru_cache(8192)
def observations(v,pair):
    q,legal,grad,_=prior.base_parts(base().early,v,pair)
    raw=prior.evidence(v,pair)
    return legal,grad[:,:,0],image_model().gradients(v,pair),raw

def options():
    # Last four columns are the archive, convolutional, joint and order effects.
    choices=[(0,0,0,0,0,0)]
    for margin in (1.01,3.01,7.01):
        for archive_bias,spatial,joint in ((.12,.75,0.),(.18,.60,.45),(.35,.75,.70)):
            choices.append((margin,archive_bias,1-spatial,spatial,joint,0.))
    choices.extend([(12,.2,.2,.8,.45,.55),(8,.32,.3,.7,.70,.7),(6,.17,.5,.5,0.,1.)])
    return choices

def scores(v,pair,config):
    limit,bias,parent_weight,image_weight,joint_weight,order_weight=config
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    dist=np.array([v.fuel_distance,v.repair_distance],dtype=float)
    stocks=np.array([v.fuel,2*v.health-1])
    slack=np.where(dist>0,stocks-dist,1.e4)
    if limit==0 or slack.min()>limit:return archive_scores(v,pair)
    own=archive_scores(v,pair).argmax()
    mask,parent,img,raw=observations(v,pair)
    assert np.array_equal(legal,mask)
    pr=parent_weight*parent+image_weight*img
    if joint_weight:
        coupled=joint_value(v,pair)
        probs=coupled[:,:,1]+.65*coupled[:,:,2]+.15*coupled[:,:,3]
        total=probs.sum(0)
        confidence=np.clip(total/18.,0.,1.)*joint_weight
        pr=(1-confidence)*pr+confidence*probs/np.maximum(probs.max(0),1.)
    possible=raw[:,:,1]>.5
    certain=raw[:,:,0]>.5
    for k in range(2):
        if (possible[:,k]&legal).any():
            pr[~possible[:,k],k]=0.
            if (possible[:,k]&legal).sum()==1:
                certain[:,k]|=possible[:,k]&legal
    pr[certain]=1.
    priority=-slack/3.
    guaranteed=stocks[::-1]-2*dist-dist[::-1]
    priority+=order_weight*np.clip(guaranteed/7,-4,4)
    priority[dist==0]=-10000
    mix=np.exp((priority-priority.max()).clip(-50,0));mix/=mix.sum()
    value=pr@mix
    value[own]+=bias
    return np.where(mask,value,-1.e6)
