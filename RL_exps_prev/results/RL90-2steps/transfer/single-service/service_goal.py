"""Learned direct-exit actions and their resource-dependent feasibility after fuel."""
from functools import lru_cache
import json
if __package__:
    from .service_runtime import HERE,MOVES,np
    from .options import geo,sensor
    from .contact import phase
else:
    from shared import HERE,MOVES,np
    from options import geo,sensor
    from contact import phase
from gate_model import moves as boundary
from release_phase import fields as late_fields

@lru_cache(maxsize=1800)
def features(v,h):
    g=geo(v,"F");l=g[:,0]>.5
    centered=np.clip((g[:,1:26]-g[l,1:26].max(0))/4,-3,0)
    exit_guide,conf=boundary(v)
    late,flags=late_fields(v,False)
    prior,_=late_fields(v,True)
    grad=sensor().gradients(v,h)
    px,py=v.position
    scale=max(1.,np.hypot(v.dx,v.dy));ex,ey=v.dx/scale,v.dy/scale
    directional=np.array([dx*ex+dy*ey for m in MOVES for dx,dy in [m.value]])
    blocks=[centered,exit_guide,exit_guide*np.clip(conf,0,1),late,prior,grad,directional[:,None]]
    for j,s in enumerate("FR"):
        choices=[(x-px,y-py) for y,row in enumerate(v.memory) for x,c in enumerate(row) if c==s]
        choices.sort(key=lambda xy:np.hypot(*xy))
        for dx,dy in choices:
            align=(dx*ex+dy*ey)/max(1.,np.hypot(dx,dy))
            blocks.append((grad[:,j]*align)[:,None])
    back=tuple(-m for m in v.last_move.value) if v.moved else (0,0)
    blocks.append(np.asarray([m.value==back for m in MOVES])[:,None])
    stock=min(v.fuel,2*v.health-1)
    goal=-g[l,4].max()+1;weighted=-g[l,5].max()+1
    now=[v.fuel/100.,v.health/100.,v.repair_distance/60.,v.fuel_distance/60.,scale/40.,
         goal/70.,weighted/100.,np.clip((stock-goal)/35,-2,2),np.clip((stock-weighted)/35,-2,2),
         np.clip((2*v.health-1-v.repair_distance)/35,-2,2),float(flags[0]),float(flags[1]),
         sum(row.count("?") for row in v.memory)/(len(v.memory)*len(v.memory[0]))]
    blocks.append(np.broadcast_to(now,(8,len(now))))
    return np.column_stack(blocks).astype(np.float32),l

@lru_cache(maxsize=4)
def read_goal(name):
    raw=json.loads((HERE/name).read_bytes())
    return tuple(np.asarray(raw[k],np.float32) for k in ("w1","b1","w2","b2"))

@lru_cache(maxsize=1600)
def outputs(v,h,file):
    x,l=features(v,h);w,b,u,c=read_goal(file)
    hidden=x@w+b
    hidden=hidden/(1.+np.exp(-hidden.clip(-30,30)))
    scores=hidden@u+c
    return scores,l

def action(config,v,h,own):
    if phase(v)!="F":return own
    g=geo(v,"F");l=g[:,0]>.5
    budget=min(v.fuel,2*v.health-1);known=-g[l,1].max()
    if known<=budget:q=g[:,1].copy()
    else:
        scores,l=outputs(v,h,config.get("model","goal1.json"))
        q=scores[:,0]+.25*scores[:,1]+.10*scores[:,2]
        p=1./(1.+np.exp(-scores[l,1].max()))
        if config.get("atlas"):
            from goal_model import prediction
            grad,dist,reachable=prediction(v,h)
            likelihood=float(np.sum(dist[:min(36,max(0,budget//4+1))]))
            p=.35*p+.35*likelihood+.30*float(reachable[0])
            q=.50*(q-q[l].max())/max(.4,float(q[l].std()))+1.5*grad
        if p<config["p"]:return own
        if config.get("limit") and -g[l,4].max()+1>min(2*v.health,v.fuel)+3:return own
        if config.get("renew"):
            home=-g[l,2].max();gap=v.fuel-home
            if 0<=gap<=5 and 100-v.fuel-home>=12 and 2*v.health>home+min(v.repair_distance,-g[l,4].max())+4:
                q=g[:,2].copy()
    q=q.copy();q[own]+=config.get("bias",.12)
    return int(np.where(l,q,-1.e8).argmax())

def preset(name):
    confidence={"svc-goal":0.,"svc-goal50":.5,"svc-goal80":.8,"svc-goal95":.95,"svc-goal-home":.70,
                "svc-goal-atlas":.55,"svc-goal-atlas85":.85}[name]
    return dict(p=confidence,limit=True,renew=name=="svc-goal-home",atlas="atlas" in name)
