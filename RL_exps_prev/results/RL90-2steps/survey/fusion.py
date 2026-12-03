"""Learned sensor and viable-action utility. Candidate vectors are compared by terminal finish."""
from functools import lru_cache
import os
import numpy as np
from policy import HERE,MOVES,prior
from path_model import PathHead
from spatial_model import SensorImage
from spatial_policy import joint_value
from maze.grid import destination

@lru_cache(1)
def components():
    image_path=HERE/os.environ.get("RL90_IMAGE_MODEL","spatial.pt")
    if image_path.name=="direction.pt":
        from directional import DirectionImage
        image=DirectionImage(image_path)
    else:
        image=SensorImage(image_path)
    return PathHead(HERE/os.environ.get("RL90_FUSION_PATH","path-pilot.pt")),image

@lru_cache(8192)
def fields(v,pair):
    path,image=components()
    m,own,viable,pref,grad=path.estimate(v,pair)
    img=image.gradients(v,pair)
    raw=prior.evidence(v,pair)
    return m,own,viable,np.exp((pref-pref[m].max()).clip(-20,0)),grad,img,raw

def options():
    result=[(.52,.8,.7,.3,.8,0.,0.,0.,0.)]
    for strength in (.3,.6,.85):
        for bias,cut,proof in ((.40,3.,1.),(.54,7.,1.),(.66,18.,0.)):
            result.append((bias,.9,.7,.3,.8,strength,cut,proof,0.))
    result.extend([(.46,1.05,.65,.25,.7,.65,5.,1.,.55),
                   (.5,.95,.70,.28,.8,.60,12.,1.,.55),
                   (.43,.85,.65,.28,.95,.38,8.,1.,.8)])
    return result

def scores(v,pair,theta):
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()==1:return np.where(legal,0.,-1.e6)
    bias,gw,vw,pw,order,new,cut,proof,joint=theta
    m,own,viable,expert,pathgrad,img,raw=fields(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float);stock=np.array([v.fuel,2*v.health-1])
    slack=stock-d;guarantee=stock[::-1]-2*d-d[::-1]
    priority=-slack/5+order*np.clip(guarantee/8,-3,3);priority[d==0]=-100
    mix=np.exp(np.clip(priority-priority.max(),-30,0));mix/=mix.sum()
    grad=pathgrad.copy()
    blend=new*np.clip((cut+3-slack)/3,0.,1.) if new else np.zeros(2)
    if np.any(blend>0):
        extra=img.copy()
        if joint:
            counts=joint_value(v,pair)
            votes=counts[:,:,1]+.65*counts[:,:,2]+.15*counts[:,:,3]
            reliability=joint*np.clip(votes.sum(0)/18,0,1)
            extra=(1-reliability)*extra+reliability*votes/np.maximum(votes.max(0),1.)
        grad=(1-blend)*grad+blend*extra
        if proof:
            for k in (0,1):
                if blend[k]<=0:continue
                possible=(raw[:,k,1]>.5)&m
                if possible.any():
                    grad[~possible,k]=0.
                    if possible.sum()==1:grad[possible,k]=1.
                grad[raw[:,k,0]>.5,k]=1.
    q=gw*(grad@mix)+vw*viable+pw*expert;q[own]+=bias
    return np.where(m,q,-1.e6)
