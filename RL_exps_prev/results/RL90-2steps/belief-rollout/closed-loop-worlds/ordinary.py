"""Conditional prospective candidate. A rule is released only after its corresponding causal test."""
import hashlib,json
from copy import copy
from functools import lru_cache
import numpy as np
from core import HERE,MOVES,Status,decide,draw,native,parent,simulated
from maze.grid import destination
@lru_cache(1024)
def proposal(v,pair):
    q=parent().scores(v,pair);own=int(q.argmax())
    if None in (v.fuel_distance,v.repair_distance) or min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>12:return None
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    if legal.sum()<2 or not legal[own]:return None
    maps,_,votes=draw(v,pair,16,True)
    if votes[0,0]<2:return None
    rates=np.divide(votes[:,1:],votes[:,:1],out=np.zeros((6,8)),where=votes[:,:1]>0)
    weights=np.array([1.,.6,.4,.25,.12,.06])*votes[:,0]/(votes[:,0]+3)
    dense=(weights@rates)/max(weights.sum(),1e-8);gap=np.maximum(rates[0]-rates[0,own],dense-dense[own]);best=gap[legal].max()
    if best<.12:return None
    allowed=legal&(gap>=best-.025);alt=int(np.where(allowed,q,-np.inf).argmax())
    return own,alt,maps[:2]
def future(e0,v,pair,phase,first,handle,horizon):
    e=copy(e0);e._memory=copy(e0._memory);e.steps=phase;w=len(v.memory[0]);e.limit=phase+8*w*len(v.memory)
    own_pair=pair;seen=set();t=0
    while e.status==Status.RUNNING:
        o=e.view
        if t:
            if horizon=='terminal':
                key=(o,own_pair,e.steps%2)
                if key in seen:return 0
                seen.add(key)
            a=decide(o,own_pair)
        else:a=first
        own_pair=(o.fuel_distance,o.repair_distance);e.step(MOVES[a]);t+=1
        if t==1 or t==horizon:
            x,y=e.position;can=e.status==Status.SUCCESS or (e.status==Status.RUNNING and native().tail(handle,y*w+x,e.fuel,e.health,e.steps%2))
            if not can or t==horizon:return int(bool(can))
    return int(e.status==Status.SUCCESS)
@lru_cache(1024)
def value(v,pair,horizon):
    z=proposal(v,pair)
    if z is None:return None
    own,alt,worlds=z;terms=[]
    for flat,_ in worlds:
        e0=simulated(flat,v,pair);handle=native().open_tail(flat,len(v.memory[0]),len(v.memory))
        try:
            for phase in (0,1):
                old=future(e0,v,pair,phase,own,handle,horizon);new=future(e0,v,pair,phase,alt,handle,horizon);terms.append(new-old)
        finally:native().close_tail(handle)
    return alt,(float(np.mean(terms)) if terms else 0.)
def action(v,pair,horizon,threshold):
    own=decide(v,pair)
    if threshold>1:return own
    z=value(v,pair,horizon)
    return z[0] if z is not None and z[1]>=threshold else own
class Policy:
    def __init__(self,config):self.config=config;self.pair=(None,None)
    def scores(self,v):
        h=self.pair;self.pair=(v.fuel_distance,v.repair_distance)
        a=action(v,h,self.config['horizon'],self.config['threshold'])
        return np.equal(np.arange(8),a).astype(float)
def load(blob):
    spec=json.loads(blob)
    assert spec['horizon'] in (1,24,'terminal') and 0<spec['threshold']<=2
    return Policy(spec)
