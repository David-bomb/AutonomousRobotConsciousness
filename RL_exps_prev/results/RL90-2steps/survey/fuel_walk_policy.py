"""Exact-length public path supports and calibrated fuel descent under a tight fuel bound."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from global_atlas import HERE,parent
from composed import late_scores
from fuel_gate import gate
from maze.interface import Move
from maze.grid import destination


@lru_cache(1)
def library():
    fn=ct.CDLL(str(HERE/"fuel_walks.dll")).fuel_walks
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*8+[np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    fn.restype=ct.c_int
    return fn


@lru_cache(2048)
def walks(v,pair):
    x,y=v.position;w=len(v.memory[0]);pos=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    prior=pos-dx-dy*w
    out=np.zeros((8,4),np.float64)
    ok=library()("".join(v.memory).encode(),w,len(v.memory),pos,prior,v.fuel_distance,v.repair_distance,
                 *[-1 if z is None else z for z in pair],out)
    assert ok==1 and np.isfinite(out).all()
    return out


@lru_cache(2048)
def inputs(v,pair):
    p=parent();q=p.adjust(v,pair)
    m=walks(v,pair);legal=q>-1.e5
    _,_,_,paths,space=p.first.inputs(v,pair)
    act,_=p.first.predict(p.net.net,v,pair)
    rank=np.clip((q-q[legal].max())/max(.5,q[legal].std()),-8,0)
    from opening_model import estimates
    opening=estimates(v,pair)
    signed=np.column_stack((paths[:,0],space[:,0],act[:,2],opening[:,0],rank))
    d=np.array([z.value for z in Move]);dx,dy=v.last_move.value if v.moved else (0,0)
    def previous_gauge(k):
        old=pair[k]
        return 0 if old is None else np.clip(old-(v.fuel_distance,v.repair_distance)[k],-1,1)
    backward=np.all(d==(-dx,-dy),axis=1)
    log=np.log(np.maximum(m,1.e-6))/5
    sc=np.array([min(1.,v.fuel_distance/32),min(1.,v.repair_distance/36),
                 np.clip((v.fuel-v.fuel_distance)/5,-1,1),np.clip((2*v.health-v.repair_distance)/35,-1,1),
                 min(len(v.memory),len(v.memory[0]))/35,previous_gauge(0),previous_gauge(1)])
    f=np.column_stack((m,log,m==0,signed,signed*m[:,[0]],signed*m[:,[2]],backward,backward*previous_gauge(0),
                       m[:,2]*sc[0],m[:,0]*sc[0],np.tile(sc,(8,1))))
    return f.astype(np.float32),m,legal


@lru_cache(1)
def weights():
    with np.load(HERE/"fuel-walk-rank.npz") as d:return d["coef"],d["mean"],d["scale"]


def options():
    return [(0,0,False)]+[(mode,margin,proof) for mode in (1,2,3) for margin,proof in ((0,True),(1,True),(1,False),(3,False))]


def scores(v,pair,params):
    q=parent().adjust(v,pair)
    late=late_scores(v,pair,1) is not None
    mode,margin,proof=params
    if not mode or not gate(v,margin,proof):return q,late
    legal=np.array([destination(v.window,(1,1),m) is not None for m in Move])
    if legal.sum()<2:return q,late
    m=walks(v,pair);possible=legal & (m[:,0]>0)
    if not possible.any():return q,late
    good=legal & (q>-1.e5)
    prior=np.clip((q-q.max())/max(.6,q[good].std()),-5,0)
    if mode==1:
        if possible[q.argmax()]:return q,late
        return np.where(possible,prior,-1.e8),late
    f,_,_=inputs(v,pair);coef,mean,scale=weights()
    z=np.clip((f-mean)/scale,-8,8)@coef[:-1]+coef[-1]
    own=q.argmax();best=np.where(possible,z,-1.e8).argmax()
    if possible[own] and z[best]-z[own]<(1.25 if mode==2 else .45):return q,late
    return np.where(possible,z+.25*prior,-1.e8),late
