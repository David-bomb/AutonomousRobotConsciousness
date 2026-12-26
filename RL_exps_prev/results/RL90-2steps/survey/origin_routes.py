"""Use plausible start and placement hypotheses before replenishment from ordinary visible geometry."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from policy import HERE,MOVES,prior
from path_model import integer
from rescue_model import reference
from maze.grid import destination

@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"origin_posterior.dll"))
    lib.read_paths.argtypes=[ct.c_char_p]
    if lib.read_paths(os.fsencode(HERE/"paths.bin"))<=0:raise ValueError("Missing training dictionary")
    lib.origin_forecast.argtypes=[ct.c_char_p,*([ct.c_int]*4),integer,integer,integer,*([ct.c_int]*3),np.ctypeslib.ndpointer(np.float64)]
    lib.origin_forecast.restype=None
    return lib

@lru_cache(2600)
def latent(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=x+y*w
    dx,dy=v.last_move.value if v.moved else (0,0)
    sites=prior.sites(v.memory,(x+v.dx,y+v.dy))
    ids=np.r_[sites[1:],sites[0]].astype(np.int32)
    gauges=np.array([v.fuel_distance,v.repair_distance],np.int32)
    prev=np.array([-1 if a is None else a for a in pair],np.int32)
    out=np.zeros((8,16))
    native().origin_forecast("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,ids,gauges,prev,
                             v.fuel,v.health,192,out)
    return out

def options():
    return [(0,0.,0.,0.,0.),(2,.65,.25,.45,.3),(2,1.4,.45,.7,.6),(6,.65,.25,.45,.3),
            (6,1.4,.45,.7,.6),(12,1.8,.7,.6,.85),(16,.8,.1,.7,.25),(24,1.5,.35,.5,.6),
            (8,2.4,1.2,.9,.5),(6,.9,0.,0.,1.)]

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    base,mask,*_=reference(v,pair);cut,gain,first,robust,strong=theta
    d=np.array([v.fuel_distance,v.repair_distance]);stock=np.array([v.fuel,2*v.health-1])
    if not gain or min(stock-d)>cut or max(v.fuel,v.health)>76:return base
    z=latent(v,pair);priority=-(stock-d)/5+.8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3)
    priority[d==0]=-100;mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    gradient=strong*z[:,4:6]+(1-strong)*z[:,2:4]
    quality=.2+.8*z[0,12]
    viable=.50*z[:,9]+.30*z[:,10]+.20*z[:,11]
    q=base+quality*(gain*(gradient@mix)+first*z[:,6]+robust*viable)
    return np.where(mask,q,-1.e6)
