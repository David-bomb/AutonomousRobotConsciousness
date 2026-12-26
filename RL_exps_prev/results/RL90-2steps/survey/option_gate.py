"""A contextual bandit over fixed action heads, learned from matched whole-trip outcomes."""
from functools import lru_cache
import json
import os
import numpy as np
from policy import HERE
from option_training import model,departure

def descriptors(width,height,sites,goal):
    def d(a,b):return abs(a[0]-b[0])+abs(a[1]-b[1])
    f=sites[:2];r=sites[2:]
    proximity=sorted(d(a,b) for a in f for b in r)
    gf=sorted(d(goal,a) for a in f);gr=sorted(d(goal,a) for a in r)
    required=min(d(goal,a)+d(a,b) for a in f for b in r)
    second=min(d(goal,b)+d(a,b) for a in f for b in r)
    return np.array([min(width,height),max(width,height),*gf,*gr,d(*f),d(*r),*proximity,
                     required,second,width*height/40],float)

@lru_cache(1024)
def extract(memory,goal):
    sites=[(x,y) for s in "FR" for y,row in enumerate(memory) for x,c in enumerate(row) if c==s]
    return descriptors(len(memory[0]),len(memory),sites,goal)

def expanded(x,center,scale):
    z=np.clip((x-center)/scale,-3,3)
    return np.concatenate([np.ones((*z.shape[:-1],1)),z,np.maximum(z-0.4,0),np.minimum(z+.4,0)],axis=-1)

def fit_ridge(x,y,lam):
    center=x.mean(0);scale=x.std(0).clip(1)
    z=expanded(x,center,scale)
    target=y-y.mean(1)[:,None]
    reg=np.eye(z.shape[1])*lam;reg[0,0]=1.
    weight=np.linalg.solve(z.T@z+reg,z.T@target)
    return dict(center=center.tolist(),scale=scale.tolist(),weight=weight.tolist())

def values(spec,x):
    return expanded(x,np.array(spec["center"]),np.array(spec["scale"]))@np.array(spec["weight"])

def pick(opts,utility):
    early,late,bias=opts
    # Pairwise marginal returns reduce the variance of sparse, discordant trips.
    v=utility.reshape(-1,2,2)
    e=(v.mean(2)[:,1]-v.mean(2)[:,0])>early
    l=(v.mean(1)[:,1]-v.mean(1)[:,0])>late
    marginal=(2*e.astype(int)+l.astype(int))
    return marginal if not bias else (utility-np.array([0,.003,.003,.005])).argmax(1)

@lru_cache(1)
def params():
    return json.loads((HERE/os.environ.get("RL90_OPTION","options-fitted.json")).read_bytes())

def options():return [(0.,0.,0),(.004,.008,0),(.008,.005,0),(0.,0.,1),(-.005,.008,0),(.008,-.005,0)]

def mode(v,theta):
    goal=(v.position[0]+v.dx,v.position[1]+v.dy)
    x=extract(v.memory,goal);return int(pick(theta,values(params()["ridge"],x)[None])[0])

def action_scores(v,pair,code):
    late=departure(code%2).decide(v,pair)
    if late is not None:return late,True
    mask,own,viable,expert,grad=model(code//2).estimate(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stocks=np.array([v.fuel,2*v.health-1])
    priority=-(stocks-d)/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    q=.8*(grad@mix)+.7*viable+.3*np.exp((expert-expert[mask].max()).clip(-20,0));q[own]+=.52
    return np.where(mask,q,-1.e6),False
