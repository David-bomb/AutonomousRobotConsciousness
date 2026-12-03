"""Ordinary comparative scoring and publicly proved resource gates for the matched arms."""
import importlib.util,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
try:
    from .infer_delay import encoded,network,advice,eligible,HERE,FAM,ROOT,torch,MOVES,family
    from .pair_model import PairNet
except ImportError:
    from infer_delay import encoded,network,advice,eligible,HERE,FAM,ROOT,torch,MOVES,family
    from pair_model import PairNet
PHASES={
    'early-strict':('early',.75,.35,.10,.28,1.18),'early':('early',.55,.24,.16,.17,1.10),
    'early-reserve':('early',.28,.17,.14,.10,1.2),'required':('required',.76,.34,.10,.26,1.3),
    'required-reserve':('required',.43,.29,.12,.19,1.25),'strict':('any',.88,.60,.055,.47,1.4),
    'cautious':('safe',.85,.49,.07,.36,1.25),'moderate':('safe',.62,.32,.10,.24,1.3),
    'crisis':('crisis',.60,.27,.13,.17,1.15),'reserve':('safe',.35,.29,.13,.17,1.3),
    'confirmed':('required',.68,.32,.10,.23,1.25),'early-vote':('early',.45,.28,.10,.18,1.2),
    'corroborated':('safe',.55,.44,.065,.31,1.35),'unanimous':('required',.80,.42,.08,.32,1.25),
    'urgent-veto':('crisis',.82,.48,.06,.38,1.25),'before-veto':('early',.75,.37,.08,.24,1.20)}
@lru_cache(1)
def proof_module():
    src=ROOT/'results/RL90-2steps/directions/family-mandatory-test/first_refuel.py';s=importlib.util.spec_from_file_location('_delay_frozen_first_fuel',src);q=importlib.util.module_from_spec(s);s.loader.exec_module(q);return q
@lru_cache(4096)
def condition(v,h):
    allowed,cert,lower=family().feasibility(v,h);f=v.fuel-v.fuel_distance;r=2*v.health-v.repair_distance;before=proof_module().no_prior_fuel(v.memory,v.position,v.fuel)
    mustf=before or lower>v.fuel;mustr=lower>2*v.health
    possible=not(mustf and f<0 or mustr and r<0)
    return allowed,cert,dict(any=True,safe=possible and f>=0,early=before and f>=0,required=possible and (mustf or mustr),crisis=possible and (before or mustf and f<=10 or mustr and r<=12))
@lru_cache(8)
def pairnet(name):
    q=PairNet();q.load_state_dict(torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)['state']);return q.eval().requires_grad_(False)
@lru_cache(4096)
@torch.inference_mode()
def pair_prob(model,v,h,b):
    xs,perm=encoded(v,h);arm=model.split('-')[-1];small=network('small-'+arm)(*xs);large=network('large-'+arm)(*xs);base=torch.tensor([int(perm[b])]);out=pairnet(model)(*xs,small,large,base)[0].softmax(-1).numpy()[perm]
    # By definition, following the parent's own command has zero counterfactual gain or harm.
    out[b,:,:]=0.;out[b,:,1]=1.;return out
def decide(model,config,v,h,q):
    b=int(q.argmax());scope,k0,min_gain,max_harm,threshold,reverse=PHASES[config];allowed,cert,scopes=condition(v,h)
    if cert or not scopes[scope] or not allowed.any():return b
    if model.startswith('pair'):
        probs=pair_prob(model,v,h,b);up=probs[:,:,2];down=probs[:,:,0];weights=np.array([0,.15,.16,.14,.12,.11,.09,.08,.07,.05,.03],np.float32);win=k0*up[:,0]+(1-k0)*(up@weights);harm=k0*down[:,0]+(1-k0)*(down@weights)
        good=allowed&(win>=min_gain)&(harm<=max_harm);value=win-1.3*harm
        if config in ('confirmed','early-vote','corroborated'):
            arm=model.split('-')[-1];one,oz=advice('small-'+arm,v,h);two,tz=advice('large-'+arm,v,h);s1=k0*one+(1-k0)*oz;s2=k0*two+(1-k0)*tz
            gain=.12 if config=='corroborated' else .07
            good&=(s1>=s1[b]+gain)&(s2>=s2[b]+gain)&(np.minimum(one,two)>=.55)
    else:
        arm=model.split('-')[-1];p1,z1=advice('small-'+arm,v,h);p2,z2=advice('large-'+arm,v,h)
        u1=k0*p1+(1-k0)*z1;u2=k0*p2+(1-k0)*z2
        value=np.minimum(u1-u1[b],u2-u2[b]);good=allowed&(np.minimum(p1,p2)>=.60)&(value>=min_gain*.6)
    if config in ('unanimous','urgent-veto','before-veto'):
        arm=model.split('-')[-1];p1,_=advice('small-'+arm,v,h);p2,_=advice('large-'+arm,v,h)
        ceiling,floor={'unanimous':(.25,.85),'urgent-veto':(.16,.90),'before-veto':(.38,.82)}[config]
        if max(p1[b],p2[b])>ceiling:return b
        good&=np.minimum(p1,p2)>=floor
    if not good.any():return b
    a=int(np.where(good,value,-8.).argmax());back=v.moved and MOVES[a]==tuple(-k for k in v.last_move.value)
    if value[a]<threshold*(reverse if back else 1.):return b
    # Use the original policy to choose among effectively equal safe alternatives.
    near=good&(value>=value[a]-.025)&(value>=threshold*(reverse if back else 1.));return a if near.sum()==1 else int(np.where(near,q,-1e30).argmax())
