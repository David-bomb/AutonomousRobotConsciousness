"""Protect a mandatory first refuel using public successor bounds and calibrated direction evidence."""
from functools import lru_cache
import numpy as np

from budget_risk import MOVES, parent, late_scores, probabilities
from closed_loop_proof import ranges
from conditioned_trees import estimates
from first_refuel import mandatory
from maze.grid import destination


def options():
    return [(0,0.,0.),(1,0.,0.),(1,1.,0.),
            (2,.45,.25),(2,.70,.35),(2,.85,.50),(3,.60,.30),(3,.80,.45),(3,.95,.60),
            (4,.45,.30),(4,.65,.38),(4,.80,.50),(4,.92,.65)]


@lru_cache(2048)
def admissible(v,pair):
    x,y=v.position;goal=x+v.dx,y+v.dy
    lx,ly=v.last_move.value if v.moved else (0,0)
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    allowed=np.zeros(8,bool)
    for a in np.flatnonzero(legal):
        dx,dy=MOVES[a].value;nextp=x+dx,y+dy
        rf,_,_=ranges(v.memory,v.position,(x-lx,y-ly),nextp,goal,(v.fuel_distance,v.repair_distance),pair)
        assert rf
        allowed[a]=min(rf)<=v.fuel-1
    return legal,allowed


@lru_cache(2048)
def tree_risk(v,pair):
    ok,votes,stats=estimates(v,pair)
    if not ok:return None,0
    weights=np.array([min(18,stats[0,2]),.35*min(12,stats[1,2])])
    if weights.sum()<3:return None,int(stats[:,2].sum())
    slack=v.fuel-v.fuel_distance
    good=votes[:,:,1]+(votes[:,:,2] if slack==1 else 0)
    return 1-np.average(good,axis=0,weights=weights),int(stats[:,2].sum())


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,threshold,margin=params
    slack=v.fuel-v.fuel_distance
    if not mode or not v.fuel_distance or slack not in (0,1) or not mandatory(v):return q,late
    legal,allowed=admissible(v,pair);own=int(q.argmax())
    if legal.sum()<2 or not allowed.any():return q,late
    if mode==1 and allowed[own]:return q,late
    if mode==1 and not threshold:return np.where(allowed,q,-1e12),late
    learned=probabilities(v,pair)[0][:,2]
    risk=learned
    if mode in (3,4):
        tree,n=tree_risk(v,pair)
        if tree is None and mode==3 and allowed[own]:return q,late
        if tree is not None:
            alpha=1. if mode==3 else min(.70,n/(n+15))
            risk=alpha*tree+(1-alpha)*learned
    good=legal & (q>-1.e5)
    prior=np.clip((q-q[own])/max(.5,q[good].std()),-4,0)
    value=-risk+.025*prior
    best=int(np.where(allowed,value,-1.e12).argmax())
    if allowed[own] and (risk[own]<threshold or value[best]-value[own]<margin):return q,late
    return np.where(allowed,value,-1.e12),late
