"""Observed-map route feasibility, including sensor constraints at the first unknown edge."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
native=ct.CDLL(str(HERE/"bounds.dll")).lower_bounds
ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
native.argtypes=[ct.c_char_p,*([ct.c_int]*4),ints,ints,ints,ints]
native.restype=None

@lru_cache(maxsize=512)
def bounds(v,hist):
    w=len(v.memory[0])
    x,y=v.position
    p=y*w+x
    prev=p
    if v.moved:
        dx,dy=v.last_move.value
        prev-=dy*w+dx
    ids=[p+w*v.dy+v.dx]
    ids.extend(Y*w+X for ch in "FR" for Y,line in enumerate(v.memory) for X,c in enumerate(line) if c==ch)
    readings=np.asarray((v.fuel_distance,v.repair_distance,*(-1 if d is None else d for d in hist)),np.int32)
    first=np.empty((8,5),np.int32)
    inter=np.empty((5,5),np.int32)
    native("".join(v.memory).encode("ascii"),w,len(v.memory),p,prev,np.asarray(ids,np.int32),
           readings,first,inter)
    return first,inter

def reachable(first,inter,fuel,health):
    # Recharging can only increase a stock. Per-site Pareto dominance therefore
    # remains valid in this relaxation with upper bound 2*h on the phase clock.
    todo=[(-1,fuel,health)]
    frontier=[[] for _ in range(5)]
    while todo:
        pos,f,h=todo.pop()
        d=first if pos==-1 else inter[pos]
        if d[0]<=min(f,h):
            return True
        for site in range(1,5):
            leg=int(d[site])
            if leg<=0 or leg>min(f,h):
                continue
            nf,nh=(100,h-leg) if site<=2 else (f-leg,200)
            if min(nf,nh)<=0 or any(pf>=nf and ph>=nh for pf,ph in frontier[site]):
                continue
            frontier[site]=[(pf,ph) for pf,ph in frontier[site] if pf>nf or ph>nh]
            frontier[site].append((nf,nh))
            todo.append((site,nf,nh))
    return False

@lru_cache(maxsize=768)
def mission_possible(v,hist):
    first,inter=bounds(v,hist)
    return np.asarray([reachable(lengths,inter,v.fuel,2*v.health) for lengths in first])
