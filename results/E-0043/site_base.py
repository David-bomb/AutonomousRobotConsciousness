"""Rank a finish and variable numbers of service sites from one public view."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, OFFSETS, BlindView, edges
from route_base import geometry


N_FEATURES = 36


def site_features(view, use_current=False):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    h,w = len(view.memory),len(view.memory[0])
    px,py = view.position
    bx,by = px+view.dx,py+view.dy
    p,goal = py*w+px,by*w+bx
    cells = np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)
    unknown,wall = cells==ord("?"),cells==ord("#")
    dist,observed,sites,kinds,seen,_,_ = geometry(view.memory,goal)
    covers = ndimage.maximum_filter(unknown.reshape(h,w),size=3,mode="constant").ravel()==0
    start = p
    fresh = view.last_move is None
    if not fresh and not use_current:
        s,e,u,v = edges(h,w)
        blocked = wall|unknown
        valid = ~(blocked[s]|blocked[e]|blocked[u]|blocked[v])
        known = csr_matrix((np.ones(valid.sum()),(s[valid],e[valid])),shape=(h*w,h*w))
        lengths = dijkstra(known,indices=p,unweighted=True)
        choices = covers & (cells==ord(".")) & np.isfinite(lengths)
        choices[goal] = False
        if choices.any():
            start = int(np.argmax(np.where(choices,lengths,-1)))
    sy,sx = divmod(start,w)
    yy,xx = np.divmod(sites,w)
    n = len(sites)
    def full(a):
        return np.broadcast_to(a,(n,))
    def bounded(a,scale):
        return np.minimum(3.,np.asarray(a)/scale)
    def cheb(x,y):
        return np.maximum(np.abs(xx-x),np.abs(yy-y))
    def projection(x,y):
        vx,vy = bx-x,by-y
        squared = max(1,vx*vx+vy*vy)
        return (np.clip(((xx-x)*vx+(yy-y)*vy)/squared,-2,3),
                np.minimum(3.,np.abs((xx-x)*vy-(yy-y)*vx)/squared))
    af,aw = projection(sx,sy)
    pf,pw = projection(px,py)
    dstart,dcurr,dgoal = dist[:,start],dist[:,p],dist[:,goal]
    readings = [None,view.fuel_distance,view.repair_distance]
    relevant = np.array([-1 if readings[k] is None else readings[k] for k in kinds])
    observed_here = observed[:,p]
    known_reach = observed_here < 9999
    count = np.bincount(kinds,minlength=3)
    nearest = np.zeros(n)
    detour = dstart+dgoal-dstart[0]
    best_detour = np.zeros(n)
    for k in range(3):
        mask = kinds==k
        if mask.any():
            nearest[mask] = dcurr[mask].min()
            best_detour[mask] = detour[mask].min()
    cols = [kinds==0,kinds==1,kinds==2,fresh,
            af,aw,pf,pw,bounded(cheb(sx,sy),25),bounded(cheb(px,py),25),bounded(cheb(bx,by),25),
            bounded(dstart,35),bounded(dcurr,35),bounded(dgoal,35),
            bounded(detour,16),bounded(dcurr+dgoal-dcurr[0],16),bounded(detour-best_detour,12),
            bounded(dcurr-nearest,12),known_reach,bounded(observed_here,35),observed_here==relevant,
            relevant>=0,bounded(np.maximum(0,relevant),25),covers[sites],seen[kinds],
            min(2.,count[1]/6),min(2.,count[2]/6), min(2.,max(abs(sx-bx),abs(sy-by))/25),
            min(2.,max(abs(sx-px),abs(sy-py))/25),min(2.,max(abs(px-bx),abs(py-by))/25),
            unknown.mean(),wall.sum()/max(1,(~unknown).sum()),float(start==p),
            -1 if readings[1] is None else min(3.,readings[1]/20),
            -1 if readings[2] is None else min(3.,readings[2]/20),
            np.log1p(count[kinds])/2]
    matrix = np.stack([full(a) for a in cols],axis=-1).astype(np.float32)
    assert matrix.shape == (n,N_FEATURES)
    mask = (kinds==0)|((sites!=p)&(relevant>=0))
    return matrix, kinds.astype(np.int64), mask, sites, start, dist, observed


