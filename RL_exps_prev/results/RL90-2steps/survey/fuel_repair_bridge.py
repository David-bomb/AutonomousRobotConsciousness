"""Activate the learned fuel-gradient ranking when an F-first walk still has a certified route to repair."""
from functools import lru_cache
import numpy as np
from composed import late_scores
from first_refuel import no_prior_fuel
from global_atlas import parent
from walk_grammar import augmented,effects,ranker
from fuel_walk_policy import inputs


def bridge(fuel,health,df,dr):
    return fuel>=df and 2*health-1>=2*df+dr and df+dr<100


def options():
    return [(0,0)]+[(mode,cut) for mode in (1,2,3) for cut in (0,1,3,8)]


@lru_cache(1536)
def probability(v,pair):
    x,walks,legal=inputs(v,pair)
    coef,m,s=ranker();z=np.clip((augmented(effects(v,pair),x)-m)/s,-8,8)@coef[:-1]+coef[-1]
    return np.where(legal & (walks[:,0]>0),1/(1+np.exp(-np.clip(z,-30,30))),0.)


def scores(v,pair,params):
    base=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,cut=params;df,dr=v.fuel_distance,v.repair_distance
    if not mode or not df or dr is None or not 0<=v.fuel-df<=cut:return base,late
    if mode>=2 and not bridge(v.fuel,v.health,df,dr):return base,late
    if not no_prior_fuel(v.memory,v.position,v.fuel):return base,late
    risk=probability(v,pair);own=int(base.argmax());best=risk.max()
    if best<(.9 if mode==3 else .6) or best-risk[own]<.25 or (mode==3 and risk[own]>.1):return base,late
    return np.where(risk>=best-1e-9,base,-np.inf),late
