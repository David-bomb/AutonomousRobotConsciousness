"""A fuel-critical intervention on the ordinary observation. Every decision is stateless."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
try:
    from .parent_fuel import wave,admissible,fields
    from .encoder import inputs,SP,G,A
    from .model import torch,Spatial,Experts
except ImportError:
    from parent_fuel import wave,admissible,fields
    from encoder import inputs,SP,G,A
    from model import torch,Spatial,Experts
HERE=Path(__file__).resolve().parent
# (fuel slack, minimum probability, improvement over wave9, required goal evidence,
# minimum health slack relative to nearest repair). Same candidates for both arms.
PRESETS={'exact':(0,.75,.35,2,1),'narrow':(1,.74,.30,1,2),'certain':(3,.85,.52,1,2),
         'common':(2,.66,.25,1,2),'medium':(4,.66,.29,1,3),'strong':(6,.78,.42,1,3),
         'urgent':(1,.60,.18,0,0),'broad':(4,.66,.27,0,2),'strict':(3,.63,.25,2,2)}
@lru_cache(1)
def spatial():
    q=Spatial();q.load_state_dict(torch.load(HERE/'spatial-init.pt',map_location='cpu',weights_only=True));return q.eval().requires_grad_(False)
@lru_cache(4)
def expert(name):
    if name not in ('ordinary','family','hard-ordinary','hard-family'):raise ValueError(name)
    if name.startswith('hard-'):
        try:from .hard_model import HardExperts
        except ImportError:from hard_model import HardExperts
        q=HardExperts()
    else:q=Experts()
    q.load_state_dict(torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)['state']);return q.eval().requires_grad_(False)
@lru_cache(4096)
@torch.inference_mode()
def encoded(v,h):
    x,perm=inputs(v,h);t=torch.from_numpy(x[None]);z,p=spatial().latent(t[:,:SP]);return z,p,t[:,SP:SP+G],t[:,SP+G:].reshape(1,8,A),perm
@lru_cache(8192)
@torch.inference_mode()
def probabilities(name,v,h):
    z,p,g,a,perm=encoded(v,h);scores,_,_=expert(name)(z,p,g,a);return scores[0,:,0].exp().numpy()[perm]
@lru_cache(4096)
def feasibility(v,h):
    x=admissible(v,h);allowed=(x[:,0]==1)&(x[:,1]==1);legal=x[:,0]==1
    # When wave9 can already finish along an observed route it keeps control.
    cert=bool(fields(v,False)[1][0]);lowgoal=int(x[legal,2].min())+1 if legal.any() else 999
    return allowed,cert,lowgoal
class Policy:
    def __init__(self,name,config):self.name=name;self.config=config
    def decide(self,v,h,base):
        slack,confidence,gain,need,repair=self.config;df=v.fuel_distance;gap=v.fuel-df
        if not(0<=gap<=slack) or not df or 2*v.health-1<df or 2*v.health-1-v.repair_distance<repair:return base
        allowed,cert,lowgoal=feasibility(v,h)
        if cert or not allowed.any():return base
        if need==2 and lowgoal<=v.fuel:return base
        if need==1 and lowgoal+max(3,df//3)<=v.fuel:return base
        scores=probabilities(self.name,v,h);best=int(np.argmax(np.where(allowed,scores,-2.)))
        if scores[best]>=confidence and scores[best]-scores[base]>=gain:return best
        return base
def make(model,preset,variant=None):
    if variant is None:
        f=HERE/'freeze.json';variant=json.loads(f.read_bytes())['variant'] if f.is_file() else 'original'
    return Policy(('hard-' if variant=='hard' else '')+model,PRESETS[preset])
