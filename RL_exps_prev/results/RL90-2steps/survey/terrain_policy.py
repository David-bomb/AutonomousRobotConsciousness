"""Calibrate action scores near service deadlines against real training neighborhoods."""
from functools import lru_cache
import numpy as np
from policy import MOVES
from fusion import fields
from terrain_model import distribution
from maze.grid import destination

def options():
    options=[(0.,0.,.52,0.,0)]
    for limit in (2.,6.,14.):
        for strength,bias in ((.55,.48),(1.25,.38),(2.2,.25)):
            options.append((limit,strength,bias,.25,0))
    options.extend([(9.,1.3,.4,.4,1),(7.,1.5,.35,.4,2),(5.,2.,.22,.2,3)])
    return options

@lru_cache(4096)
def terrain_fields(v,pair):
    shape,counts=distribution(v,pair)
    mask,own,viable,expert,grad,img,evidence=fields(v,pair)
    # Normalize the likelihood from reference neighborhoods over the actually legal alternatives.
    scores=np.clip(shape,0,1)*mask[:,None,None]
    return mask,own,viable,expert,grad,img,evidence,scores,counts

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    limit,strength,bias,diverse,variant=theta
    mask,own,viable,expert,grad,img,evidence,patch,counts=terrain_fields(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float);stocks=np.array([v.fuel,2*v.health-1])
    slack=stocks-d;priority=-slack/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3)
    priority[d==0]=-1.e4
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    urgency=np.clip((limit+3-slack)/3,0,1)*(d>0)
    original=.8*(grad@mix)+.7*viable+.3*expert;original[own]+=.52
    if not strength or not urgency.any():return np.where(mask,original,-1.e6)
    blended=(1-diverse)*patch[:,:,variant]+diverse*img
    for k in (0,1):
        if counts[k,variant]<1.e-8:blended[:,k]=img[:,k]
        possible=(evidence[:,k,1]>.5)&mask
        if possible.any():
            blended[~possible,k]=0.
            if possible.sum()==1:blended[possible,k]=1.
        blended[evidence[:,k,0]>.5,k]=1.
    influence=mix*urgency
    q=original+strength*(blended@influence)
    q[own]-=(.52-bias)*influence.sum()
    return np.where(mask,q,-1.e6)
