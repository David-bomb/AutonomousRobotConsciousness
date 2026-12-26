"""Gather public evidence for the existing composition and a weaker H24 vote; no simulator access."""
from functools import lru_cache
import sys
import numpy as np
from global_atlas import HERE
from first_refuel import no_prior_fuel
from fuel_repair_bridge import probability
sys.path.insert(0,str(HERE.parent))
from composition_entry import modules,proposals,combine


@lru_cache(1024)
def candidate(v,pair):
    if not no_prior_fuel(v.memory,v.position,v.fuel):return None
    df,dr=v.fuel_distance,v.repair_distance
    if df is None or dr is None:return None
    sf=v.fuel-df;sr=2*v.health-1-dr
    if min(sf,sr)>12:return None
    origin,_,belief=modules()
    if max(origin.runtime.fp.coverage(v.memory))>=9:return None
    names=("origin","capacity","h24")
    acts=proposals(v,pair,names);own=acts["w9"]
    strong=combine(own,[acts[k] for k in names])
    forecast=belief._impl.value(v,pair,24)
    if strong!=own:a=strong
    elif forecast is not None and forecast[0]!=own and forecast[1]>=.25:a=int(forecast[0])
    else:return None
    if a==own:return None
    predicted=probability(v,pair)
    p0=float(max(0.,predicted[own]));p1=float(max(0.,predicted[a]))
    legal=origin.runtime.legal(v)
    oldf=0 if pair[0] is None else int(np.clip(pair[0]-df,-1,1))
    oldr=0 if pair[1] is None else int(np.clip(pair[1]-dr,-1,1))
    hscore=0. if forecast is None or forecast[0]!=a else float(forecast[1])
    values=[float(acts[n]==a) for n in names]+[int(strong!=own),hscore,p0,p1,p1-p0,
        np.clip(sf,-5,30)/10.,np.clip(sr,-5,50)/18.,df/30.,dr/30.,v.fuel/50.,v.health/50.,
        oldf,oldr,float(v.last_move is None),legal.sum()/4.,len(v.memory)/35.,len(v.memory[0])/35.,
        (p1-p0)*int(sf<=1),(p1-p0)*int(sf<sr),hscore*int(sf<=3)]
    return int(a),int(own),np.asarray(values),bool(strong!=own)
