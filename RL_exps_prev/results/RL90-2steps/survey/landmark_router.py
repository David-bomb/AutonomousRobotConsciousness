"""Select a movement controller from fixed public dimensions and coarse station separations."""
from functools import lru_cache
import json
import numpy as np
from composed import late_scores,correction
from global_atlas import parent,HERE
from opening_model import scores as opening_scores


@lru_cache(4096)
def points(memory):
    return tuple(tuple((x,y) for y,line in enumerate(memory) for x,c in enumerate(line) if c==kind)
                 for kind in "FR")


def separation(a,b):
    dx,dy=abs(a[0]-b[0]),abs(a[1]-b[1])
    return max(dx,dy),dx+dy


@lru_cache(512)
def fixed_features(w,h,f,r,goal):
    groups=[[(f[0],f[1])],[(r[0],r[1])],[(a,b) for a in f for b in r],
            [(a,goal) for a in f],[(a,goal) for a in r]]
    result=[min(w,h),max(w,h)]
    for ends in groups:
        distances=[separation(a,b) for a,b in ends]
        for metric in zip(*distances):
            result.extend(z//3 for z in sorted(metric))
    boundary=lambda p:min(p[0],p[1],w-1-p[0],h-1-p[1])//3
    result.extend(sorted(map(boundary,f)));result.extend(sorted(map(boundary,r)))
    result.append(boundary(goal))
    return tuple(result)


def signature(v):
    f,r=points(v.memory)
    return fixed_features(len(v.memory[0]),len(v.memory),f,r,(v.position[0]+v.dx,v.position[1]+v.dy))


@lru_cache(8192)
def expert(v,pair,k):
    solver=parent()
    if k==0:return solver.adjust(v,pair)
    policy=solver.first
    if k==1:return policy.baseline(v,pair)
    if k==2:return opening_scores(v,pair,(0,.65,.42,.5,.65))[0]
    if not policy.active(v):return policy.baseline(v,pair)
    act,order=policy.predict(solver.net.net,v,pair)
    if k==3:order=np.array([1.,0.,1.])
    if k==4:order=np.array([0.,1.,0.])
    return policy.adjusted(v,pair,(act,order),(False,.2,3.5,0.))


@lru_cache(1)
def trees():
    return json.loads((HERE/"landmark-router-trees.json").read_bytes())["menus"]


def choose(features,node):
    while "expert" not in node:
        node=node["left"] if features[node["feature"]]<=node["threshold"] else node["right"]
    return node["expert"]


def options():
    return [(i,) for i in range(13)]


def scores(v,pair,config):
    config,=config
    end=late_scores(v,pair,1)
    if end is not None:return correction().adjust(v,pair,end,True),True
    k=0 if config==0 else choose(signature(v),trees()[config-1])
    return expert(v,pair,k),False
