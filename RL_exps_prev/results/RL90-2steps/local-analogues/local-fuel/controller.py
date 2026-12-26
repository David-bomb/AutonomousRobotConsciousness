from functools import lru_cache
import json,importlib
import numpy as np
try:
    from .common import HERE,MOVES,q9,legal,read
    from . import analogs
except ImportError:
    from common import HERE,MOVES,q9,legal,read
    import analogs
grammar=importlib.import_module("walk_grammar")
walk=importlib.import_module("fuel_walk_policy")
gate=importlib.import_module("fuel_gate").gate
def domain(v,old):
    return (None not in old and v.moved and v.last_move is not None and 1<=v.fuel_distance<=24
            and gate(v,2,True) and len(legal(v))>=2)
@lru_cache(1024)
def prior(v,old):
    features,m,mask=walk.inputs(v,old);stats=grammar.effects(v,old);x=grammar.augmented(stats,features)
    coef,mean,scale=grammar.ranker();z=np.clip((x-mean)/scale,-8,8)@coef[:-1]+coef[-1]
    p=1/(1+np.exp(-np.clip(z,-50,50)));return p,np.asarray(mask,bool)&(m[:,0]>0),stats[:,0]
def fields(v,old,which=analogs.MODES):
    if not domain(v,old):return None
    p,possible,turn=prior(v,old);patch,args=analogs.encode(v,old)
    out={}
    for name in which:
        h,counts=analogs.query(patch,args,analogs.MODES.index(name))
        out[name]=dict(local=h.tolist(),p=(.55*h+.45*p).tolist(),stats=counts.tolist())
    return dict(grammar=p.tolist(),turn=turn.tolist(),possible=possible.tolist(),methods=out)
def selected(z,own,mode,threshold):
    if z is None:return own
    f=z["methods"][mode];mask=np.array(z["possible"]);p=np.array(f["p"])
    if f["stats"][2]<12 or not mask.any():return own
    a=int(np.argmax(np.where(mask,p,-100)))
    return a if p[a]-p[own]>threshold else own
class Controller:
    def __init__(self,threshold,mode="full"):
        self.threshold=threshold;self.mode=mode;self.previous=(None,None);analogs.loaded()
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None)
            self.previous=v.fuel_distance,v.repair_distance
        q=np.asarray(q9(v,previous),float).copy();own=int(q.argmax())
        a=selected(fields(v,tuple(previous),(self.mode,)),own,self.mode,self.threshold)
        if a!=own:q[a]=q.max()+1
        return q
    def choose(self,v):return MOVES[int(np.argmax(self.scores(v)))]
def load(serialized=None):
    d=json.loads(serialized) if serialized else read(HERE/"choice.json")
    return Controller(d["threshold"])
