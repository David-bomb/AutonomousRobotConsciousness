"""Estimate fatal resource shortfalls using exact gauge matches in hypothetical maps."""
from functools import lru_cache
import numpy as np
from global_atlas import HERE,parent
from composed import late_scores
from first_refuel import no_prior_fuel
from mixed_worlds import estimates
from maze.grid import destination
from maze.interface import Move

MOVES=tuple(Move)


def active(fuel,health,fd,rd):
    return (fd>0 and -1<=fuel-fd<=2) or (rd>0 and -1<=2*health-rd<=2)


def features(out,stats,legal,first,fuel,hp,fd,rd,pf,pr,own):
    gap=fuel-fd
    # An exact F descent is required with zero spare moves. With one spare turn a plateau also suffices.
    miss=np.zeros((4,8))
    for g in range(4):
        predicted=out[g,:,5]
        if first and gap in (0,1):
            predicted=np.maximum(predicted,1-out[g,:,1]-(out[g,:,2] if gap==1 else 0))
        if first and gap<0:predicted=np.ones(8)
        miss[g]=np.where(out[g,:,0]>0,predicted,0.)
    n=np.array([stats[g%2,2 if g<2 else 3] for g in range(4)])
    # Cap repeated similar layouts before combining the independent and route-conditioned proposals.
    wt=np.minimum(16,n[:2]).astype(float)
    pooled=wt@miss[:2]/max(1,wt.sum())
    expanded=np.minimum([16,16,8,8],n).astype(float)
    combined=expanded@miss/max(1,expanded.sum())
    public=np.array([float(first),np.clip(gap,-12,12)/6,np.clip(2*hp-rd,-30,30)/12,
                     fuel/60,hp/60,fd/35,rd/35,0 if pf<0 else pf-fd,0 if pr<0 else pr-rd,
                     np.log1p(n[0])/4,np.log1p(n[1])/4,np.log1p(n[2])/4,np.log1p(n[3])/4])
    block=out[:,:,1:].transpose(1,0,2).reshape(8,-1)
    x=np.column_stack([block,miss.T,pooled,combined,np.arange(8)==own,np.tile(public,(8,1))])
    return x.astype(np.float32),pooled,combined,bool(wt.sum()),legal


@lru_cache(1)
def weights():
    with np.load(HERE/"mixed-budget-weights.npz") as saved:
        return tuple(saved[k].copy() for k in ("coef","center","scale"))


@lru_cache(1024)
def probabilities(v,pair,own):
    out,stats=estimates(v,pair)
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    x,pooled,combined,ok,_=features(out,stats,legal,no_prior_fuel(v.memory,v.position,v.fuel),
        v.fuel,v.health,v.fuel_distance,v.repair_distance,*(-1 if z is None else z for z in pair),own)
    coef,center,scale=weights()
    logits=np.clip((x-center)/scale,-8,8)@coef[:-1]+coef[-1]
    learned=1/(1+np.exp(-logits.clip(-30,30)))
    return (pooled,combined,learned,(combined+learned)/2),ok,legal


def options():
    return [(0,0.,0.)]+[(mode,t,m) for mode in (1,2,3,4) for t,m in ((.45,.28),(.65,.41),(.85,.58))]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,t,m=params
    if not mode or not active(v.fuel,v.health,v.fuel_distance,v.repair_distance):return q,late
    if sum(destination(v.window,(1,1),a) is not None for a in MOVES)<2:return q,late
    own=int(q.argmax());risks,ok,legal=probabilities(v,pair,own)
    if not ok or not legal[own]:return q,late
    risk=risks[mode-1];best=risk[legal].min()
    if risk[own]<t or risk[own]-best<m:return q,late
    return np.where(legal & (risk<=best+.025),q,-1.e12),late
