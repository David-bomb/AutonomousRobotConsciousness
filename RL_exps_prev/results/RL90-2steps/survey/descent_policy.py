"""Prefer directions consistent with the current and previous service readings."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from policy import HERE,MOVES
from maze.grid import destination
from composed import correction,early_score,late_scores


@lru_cache(1)
def native():
    f=ct.CDLL(str(HERE/"descent_proof.dll")).descent_proof
    f.argtypes=[ct.c_char_p]+[ct.c_int]*11+[np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")]
    f.restype=None
    return f


@lru_cache(4096)
def evidence(v,pair,depth=1):
    w=len(v.memory[0])
    x,y=v.position
    pos=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    prev=pos-dx-w*dy if None not in pair else -1
    legal=sum(1<<i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None)
    out=np.zeros(17,np.int32)
    native()("".join(v.memory).encode(),w,len(v.memory),pos,prev,pos+v.dx+w*v.dy,v.fuel_distance,
             v.repair_distance,*[-1 if z is None else z for z in pair],legal,depth,out)
    return out[:16].reshape(8,2),int(out[-1])


def options():
    return [(0,0,0)]+[(scale,slack,mode) for slack in (2,7,30) for scale,mode in ((.7,0),(2.,0),(1.2,1),(2.,2))]


def scores(v,pair,config):
    late=late_scores(v,pair,1)
    if late is not None:return correction().adjust(v,pair,late,True),True
    q=correction().adjust(v,pair,early_score(v,pair),False)
    scale,slack,mode=config
    free=(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    mask=q>-1.e5
    if not scale or mask.sum()<2 or min(free)>slack:return q,False
    info,_=evidence(v,pair)
    k=int(free[1]<free[0])
    sign=info[:,k]
    downhill=(sign&1)!=0
    if not downhill[mask].any():return q,False
    if mode==1 and downhill[mask].sum()!=1:return q,False
    if mode==2 and abs(free[0]-free[1])<3:
        both=downhill & ((info[:,1-k]&1)!=0)
        if both[mask].any():downhill=both
    gain=downhill.astype(float)+.45*(sign==1)-.45*(sign==4)
    return np.where(mask,q+scale*(gain-gain[mask].max()),-1.e6),False
