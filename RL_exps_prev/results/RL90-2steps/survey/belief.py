"""Action return features from latent completions conditioned on two measured geodesic paths."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from policy import prior,MOVES
from path_model import lib,dictionary
from fusion import fields
from maze.grid import destination

@lru_cache(1)
def kernel():
    dictionary()
    f=lib.posterior
    iv=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    f.argtypes=[ct.c_char_p,*([ct.c_int]*4),iv,iv,iv,*([ct.c_int]*3),np.ctypeslib.ndpointer(np.float64)]
    f.restype=None
    return f

@lru_cache(4096)
def scenarios(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    ux,uy=v.last_move.value if v.moved else (0,0)
    ids=prior.sites(v.memory,(x+v.dx,y+v.dy))
    ordered=np.r_[ids[1:],ids[0]].astype(np.int32)
    now=np.array([v.fuel_distance,v.repair_distance],dtype=np.int32)
    old=np.array([-1 if k is None else k for k in pair],dtype=np.int32)
    out=np.zeros((8,16))
    kernel()("".join(v.memory).encode("ascii"),w,len(v.memory),p,p-ux-w*uy,ordered,now,old,v.fuel,v.health,96,out)
    return out

def options():
    # Threshold, residual scale, learned archive action bias, posterior decline and lookahead.
    opts=[(0,0,.52,0.,0.)]
    for cutoff in (2.,6.,16.):
        for value,direction,future in ((.55,.65,.50),(1.15,1.05,.8),(1.8,1.5,1.2)):
            opts.append((cutoff,value,.51,direction,future))
    opts.extend([(8,1.8,.35,1.7,1.),(6,2.5,.45,.8,1.5),(14,.9,.62,2.,.6)])
    return opts

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    cutoff,value,bias,direction,future=theta
    mask,own,viable,expert,grad,img,evidence=fields(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float);stocks=np.array([v.fuel,2*v.health-1])
    slack=stocks-d
    priority=-slack/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    q=.8*(grad@mix)+.7*viable+.3*expert
    q[own]+=bias
    active=slack[np.argmax(priority)]
    if cutoff and active<=cutoff:
        z=scenarios(v,pair);confidence=.25+.75*np.sqrt(z[0,11])
        vr=.60*z[:,3]+.25*z[:,4]+.15*z[:,5]
        probe=z[:,10]
        vote=.72*(z[:,:2]@mix)+.28*(z[:,8:10]@mix)
        q+=confidence*(value*vr+direction*vote+future*probe)
    return np.where(mask,q,-1.e6)
