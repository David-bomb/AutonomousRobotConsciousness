"""Score one real move from a frozen policy's local response to virtual stock changes."""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from global_atlas import HERE, parent
from composed import correction, late_scores

OFFSETS=((0,0),(-2,0),(2,0),(-4,0),(4,0),(0,-1),(0,1),(0,-2),(0,2),(-2,-1),(2,1))


@lru_cache(2048)
def probes(view, pair):
    baseline=parent()
    responses=[]
    for df, dh in OFFSETS:
        perturbed=replace(view,fuel=min(100,max(1,view.fuel+df)),health=min(100,max(1,view.health+dh)))
        responses.append(baseline.adjust(perturbed,pair))
    return np.array(responses)


def features(responses, fuel, health, df, dr):
    legal=responses[0]>-1e5
    evidence=[]
    for q in responses:
        mask=legal & (q>-1e5)
        if not mask.any():mask=legal
        norm=(q-q[mask].max())/max(.45,float(np.std(q[mask])))
        p=np.where(mask,np.exp(np.clip(norm,-18,0)),0.)
        evidence.append(p/p.sum())
    p=np.array(evidence)
    slack=np.clip((12-min(fuel-df,2*health-1-dr))/12,0,1)
    count=np.bincount(p.argmax(axis=1),minlength=8)/len(p)
    cold=p[[1,3,5,7,9]].mean(axis=0)
    warm=p[[2,4,6,8,10]].mean(axis=0)
    gap=np.minimum(cold,warm)-p[0]
    return np.column_stack([*p,p.mean(0),p.min(0),p.max(0),p.std(0),count,cold,warm,
                            gap,slack*gap,slack*count,(fuel<2*health)*gap])


@lru_cache(1)
def trained():
    return np.load(HERE/"sensitivity-rank.npy")


def options():
    return [(0,0.)]+[(mode,gain) for mode in (1,2,3) for gain in (.5,1.4,3.,8.)]


def scores(view,pair,params):
    tail=late_scores(view,pair,1)
    if tail is not None:return correction().adjust(view,pair,tail,True),True
    q=parent().adjust(view,pair)
    mode,gain=params
    mask=q>-1e5
    if not mode or mask.sum()<2 or max(view.fuel,view.health)>=90:return q,False
    responses=probes(view,pair)
    if np.all(responses.argmax(1)==int(q.argmax())):return q,False
    x=features(responses,view.fuel,view.health,view.fuel_distance,view.repair_distance)
    if mode==1:value=x[:,11]+.3*x[:,15]
    elif mode==2:value=x[:,16]+.3*x[:,12]
    else:value=x@trained()
    return np.where(mask,x[:,0]+gain*(value-value[mask].max()),-1e6),False
