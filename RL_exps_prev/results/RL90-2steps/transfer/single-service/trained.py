"""Frozen after-service action scorer. Runtime inputs are a view and two prior readings."""
from functools import lru_cache
from pathlib import Path
import json
if __package__:
    from .service_runtime import HERE,np,stage,wave,legal
    from .options import candidates,design,geo
else:
    from shared import HERE,np,stage,wave,legal
    from options import candidates,design,geo

EXPERTS=("seek","exit","excursion","hybrid")

def context(v,k):
    g=geo(v,k);l=g[:,0]>.5
    stock=2*v.health-1 if k=="F" else v.fuel
    d=v.repair_distance if k=="F" else v.fuel_distance
    limit=min(v.fuel,2*v.health-1)
    lower=-g[l,4].max()+1
    return [stock-d,limit-lower,lower-d,d,float(g[l,1].max()>-120),stock]

@lru_cache(maxsize=24)
def weights(name):
    return json.loads((HERE/name).read_bytes())

@lru_cache(maxsize=2048)
def base_fields(v,h,own):
    return design(v,h,own)

def choice(model,v,h,own,threshold=None):
    if model["type"]=="proof":
        if __package__:from .proof_policy import action as prove
        else:from proof_policy import action as prove
        return prove(model,v,h,own)
    if model["type"]=="composed":
        if __package__:from .service_choice import action as route
        else:from service_choice import action as route
        return route(model,v,h,own)
    k=stage(v)
    if not k or legal(v).sum()<2:return own
    typ=model["type"]
    if typ=="sign":
        if __package__:from .sign import select
        else:from sign import select
        if threshold is not None:model=dict(model,threshold=threshold)
        return select(model,v,h,own)
    g=geo(v,k);l=g[:,0]>.5
    if -g[l,1].max()<=min(v.fuel,2*v.health-1):return own
    if typ=="option":
        z=context(v,k);choice=None
        for r in model["rules"]:
            if r["kind"]==k and all(lo<=z[j]<=hi for j,lo,hi in r["bounds"]):
                choice=r["expert"];break
        if choice is None:return own
        c,_=candidates(v,h,k);q=c[:,EXPERTS.index(choice)].copy()
        q[own]+=.1
    else:
        level=model["threshold"] if threshold is None else threshold
        if "kinds" in model and k not in model["kinds"]:return own
        z=context(v,k)
        if model.get("slack") is not None and z[0]>model["slack"]:return own
        x,l=base_fields(v,h,own)
        q=x@np.asarray(model["coef"],dtype=np.float32)
        q[own]+=level
    return int(np.where(l,q,-1.e8).argmax())

def action(name,v,h,own):
    f,_,t=name.partition("@")
    return choice(weights(f),v,h,own,float(t) if t else None)

class Policy:
    def __init__(self,model): self.model=model
    def adjust(self,view,previous,scores):
        base=np.asarray(scores)
        own=int(base.argmax())
        a=choice(self.model,view,tuple(previous or (None,None)),own)
        if a==own:return base
        result=base.copy()
        result[a]=base[own]+1.
        return result
    def scores(self,view,previous=(None,None)):
        return self.adjust(view,previous,wave().scores(view,previous))

def load(path=None):
    return Policy(json.loads(Path(path or HERE/"weights.json").read_bytes()))
