from functools import lru_cache
import importlib
import numpy as np
try:
    from .common import MOVES,base,walk,grammar,legal
    from .station import station_mask
except ImportError:
    from common import MOVES,base,walk,grammar,legal
    from station import station_mask
necessary=importlib.import_module("necessary_order");order=importlib.import_module("service_order_bound")
layouts=importlib.import_module("layout_weights");growth=importlib.import_module("growth_sampling")
def allowed_state(v,old):
    return bool(v.fuel_distance and 0<=v.fuel-v.fuel_distance<=1 and len(legal(v))>=2 and
                necessary.no_prior_fuel(v.memory,v.position,v.fuel) and necessary.certificate(v,old)[0]==1)
@lru_cache(3500)
def core(v,old):
    feats,m,lmask=walk.inputs(v,old);stats=grammar.effects(v,old);coef,mean,scale=grammar.ranker()
    zz=np.clip((grammar.augmented(stats,feats)-mean)/scale,-8,8)@coef[:-1]+coef[-1]
    gram=1/(1+np.exp(-np.clip(zz,-40,40)));_,masks=necessary.certificate(v,old)
    permit=np.asarray(lmask,bool)&(m[:,0]>0)&((masks&1)>0);real=np.zeros(8,bool);real[legal(v)]=True
    reverse=-1
    if v.moved and v.last_move and old[0] is not None:
        dx,dy=v.last_move.value;reverse=next(a for a,k in enumerate(MOVES) if k.value==(-dx,-dy))
    q=np.asarray(base.q9(v,old),float);return gram,permit,real,reverse,q,feats,stats,m
def exact(v,old,prob,r):
    p=np.asarray(prob,float).copy()
    if r>=0:p[r]=float(old[0]==v.fuel_distance-1)
    return p
def best(q,prob,mask):
    if not np.any(mask):return int(q.argmax())
    top=prob[mask].max();return int(np.where(mask&(prob>=top-1e-10),q,-np.inf).argmax())
