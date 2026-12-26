"""Public fuel feasibility at slack zero and one with frozen family or ordinary probabilities."""
import importlib,importlib.util,json,os,sys
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom')));FROZEN=ROOT/'results/RL90-2steps/directions/family-fuel'
sys.path.insert(0,str(HERE))
from first_refuel import mandatory
PRE={'balanced':(.60,.36),'medium':(.75,.40),'certain':(.90,.35),'strict':(.97,.22)}
@lru_cache(1)
def backend():
    if sha256((FROZEN/'freeze.json').read_bytes()).hexdigest()!='a60d54a9a7e944037bbc901a5610dc526d6a25edd9145984466161e51e8dc9a0':raise ValueError('Different parent family-fuel release')
    spec=importlib.util.spec_from_file_location('_mandatory_frozen_family_entry',FROZEN/'fuel_entry.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry);c=entry.load((FROZEN/'selection.json').read_bytes());mod=importlib.import_module(type(c.policy).__module__);return c.parent,mod
@lru_cache(4096)
def scores(v,h):return backend()[0].scores(v,h)
@lru_cache(4096)
def eligible(v):return v.fuel_distance is not None and v.fuel_distance>0 and 0<=v.fuel-v.fuel_distance<=1 and mandatory(v)
@lru_cache(4096)
def bounds(v,h):
    _,m=backend();raw,perm=m.inputs(v,h);f=raw[m.SP+m.G:].reshape(8,m.A)[perm].astype(int)-100;pi=m.admissible(v,h);legal=f[:,0]==1;remaining=v.fuel-v.fuel_distance;delta=np.array([-1,0,1]);lo=pi[:,3]-v.fuel_distance;hi=f[:,11];plausible=(delta[None]>=lo[:,None])&(delta[None]<=hi[:,None]);plausible[~plausible.any(1)]=True
    if v.moved and h[0] is not None:
        back=f[:,14]==1;plausible[back]=delta==h[0]-v.fuel_distance
    allowed=legal&(pi[:,1]==1);bad=delta>=remaining;return plausible,allowed,bad
@lru_cache(8192)
def risk(name,v,h):
    _,m=backend();ok,allowed,bad=bounds(v,h);z,prior,g,actions,perm=m.encoded(v,h)
    with m.torch.inference_mode():mix=m.expert(name)(z,prior,g,actions)[0][0].exp().numpy()[perm]
    p=mix*ok;return (p[:,bad].sum(1)/p.sum(1).clip(1e-12)).astype(float)
def action(name,key,v,h,q):
    base=int(q.argmax())
    if name=='parent':return base
    if name=='previous':return backend()[1].make('family','exact','original').decide(v,h,base)
    if not eligible(v):return base
    ok,allowed,bad=bounds(v,h)
    if name=='proof':
        guaranteed_bad=~ok[:,~bad].any(1);candidates=allowed&~guaranteed_bad
        if not guaranteed_bad[base]:return base
        proven_safe=candidates&~ok[:,bad].any(1)
        if proven_safe.any():candidates=proven_safe
    else:
        score=risk(name,v,h);high,low=PRE[key]
        if score[base]<high:return base
        candidates=allowed&(score<=low)
    if not candidates.any():return base
    return int(np.where(candidates,q,-np.inf).argmax())
def adjusted(name,key,v,h):
    q=scores(v,h);b=int(q.argmax());a=action(name,key,v,h,q)
    if a==b:return q
    r=q.copy();r[a]=q[b]+max(1.,abs(float(q[b]))*.01);return r
