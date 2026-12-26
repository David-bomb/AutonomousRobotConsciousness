"""Infer prior endpoints and durations from only the current visible memory and two readings."""
from functools import lru_cache
from pathlib import Path
import ctypes
import numpy as np
HERE=Path(__file__).resolve().parent
TIERS=((9,13,28,5,8,7,12),(11,14,38,3,6,5,9),(13,17,48,2,4,3,6),(15,18,58,0,2,1,4))
@lru_cache(1)
def native():
    dll=ctypes.CDLL(str(HERE/"reverse2.dll"))
    ints=np.ctypeslib.ndpointer(dtype="int32",flags="C_CONTIGUOUS")
    dll.infer.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ints,ctypes.c_int,ints,ints,ints]
    dll.infer.restype=ctypes.c_int
    return dll.infer
@lru_cache(2048)
def evidence(v,pair):
    w=len(v.memory[0]);h=len(v.memory);s="".join(v.memory)
    loc=[i for kind in "FR" for i,ch in enumerate(s) if ch==kind]
    if len(loc)!=4:return None
    x,y=v.position;p=x+y*w
    goals=np.asarray([*loc,p+v.dx+v.dy*w],np.int32)
    dx,dy=v.last_move.value if v.last_move and v.moved else (0,0)
    old=p-dx-dy*w
    candidates=np.zeros((h*w,25),np.int32);local=np.zeros(95,np.int32);info=np.zeros(6,np.int32)
    n=native()(s.encode(),w,h,p,old,goals,12000,candidates,local,info)
    if not n:return None
    cand=candidates[:n].copy()
    tiers=[t for t in TIERS if t[0]<=w//2<=t[1] and t[0]<=h//2<=t[1]]
    if not tiers:return None
    t=np.arange(85,dtype=int)[None,:]
    fuel=v.fuel+t;repair=v.health+t//2
    small=np.minimum(fuel,repair);large=np.maximum(fuel,repair)
    nr=n;weights=np.zeros((nr,t.size,4),np.float32)
    upper_direct=cand[:,16,None]
    lo_pair=local[45:70].reshape(5,5);hi_pair=local[70:95].reshape(5,5)
    for a,b,min_direct,m1lo,m1hi,m2lo,m2hi in tiers:
        max_direct=min_direct+26
        req=(t>=cand[:,3,None])&(large<np.minimum(max_direct,upper_direct))&(fuel!=repair)
        req &= (cand[:,11,None]<=max_direct)&(upper_direct>=min_direct)
        for i in range(4):
            typ=i//2
            readings=v.fuel_distance if typ==0 else v.repair_distance
            pre=pair[typ] if pair[typ] is not None else readings
            low_i=np.maximum.reduce([cand[:,7+i],readings-cand[:,2],pre-cand[:,1]])[:,None]
            dlow=np.maximum(np.maximum(4,small-m1hi),low_i)
            dhigh=np.minimum(np.minimum(np.minimum(27,small-m1lo),cand[:,12+i,None]),np.minimum(upper_direct,max_direct)//2)
            req_kind=req & ((fuel<repair) if typ==0 else (repair<fuel))
            for j in ((2,3) if typ==0 else (0,1)):
                low_leg=max(4,int(lo_pair[i,j]))
                high_leg=min(43,int(hi_pair[i,j]))
                if low_leg>high_leg or lo_pair[j,4]>93 or low_leg+lo_pair[j,4]>99:continue
                lo=np.maximum(dlow,large-m2hi-high_leg)
                hi=np.minimum(dhigh,large-m2lo-low_leg)
                # Count compatible integer lengths. This weight is a heuristic over
                # route hypotheses. It does not assert independent uniform maps.
                weights[:,:,i]+=np.where(req_kind,np.maximum(0,hi-lo+1),0)
    feasible=weights.sum(axis=-1)>0
    weighted=weights/(np.maximum(1,weights.sum(axis=-1,keepdims=True)))
    min_duration=cand[:,3].min()
    elapsed=np.exp(-.63*np.maximum(0,t-cand[:,3,None])-.92*(cand[:,3,None]-min_duration))
    post=weighted*elapsed[:,:,None]
    return cand,local,info,feasible,post,goals

def distribution(ev,mode,true=None):
    cand,local,info,feasible,post,goals=ev
    valid=post.sum(axis=2)
    if mode=="inv":
        mat=post
    else:
        if mode=="old":
            u=int(info[0]);t=int(info[1])
        elif mode=="true":
            u,t=true
        else:raise ValueError(mode)
        match=np.flatnonzero(cand[:,0]==u)
        if not len(match):match=[int(np.argmin(cand[:,3]))]
        k=int(match[0]);t=min(84,max(0,t))
        mat=np.zeros_like(post);mat[k,t]=post[k,t]
        if mat.sum()==0:mat[k,t]=.25
    if mat.sum()==0:
        mat=np.zeros_like(post);j=cand[:,3].argmin();mat[j,min(84,cand[j,3])]=.25
    return mat/max(float(mat.sum()),1e-30)

def route_features(v,ev,mode,true=None):
    cand,local,info,feasible,post,goals=ev
    if mode=="rank":
        if __package__:from .rank import ranked
        else:from rank import ranked
        prob=ranked(v,ev)
    else:prob=distribution(ev,mode,true)
    cs=prob.sum((1,2));ts=prob.sum((0,2));targets=prob.sum((0,1))
    t=np.arange(len(ts));ft=v.fuel+t;ht=v.health+t//2
    d=local[:45].reshape(5,9);delta=np.clip(d[:,:8]-d[:,8,None],-1,1).T
    directions=cs@cand[:,17:25]
    w=len(v.memory[0]);x,y=v.position
    px=(cand[:,0]%w-x);py=(cand[:,0]//w-y)
    meanx=cs@px;meany=cs@py
    mass=prob.sum(axis=1);avg_t=ts@t
    feats=[]
    for a,(dx,dy) in enumerate(((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))):
        toward_start=directions[a]
        rel=np.stack([np.sign(px)*dx,np.sign(py)*dy],axis=1).sum(1)
        cell_scores=-delta[a,:4]
        features=[avg_t/25,np.sqrt(ts@((t-avg_t)**2))/12,ts@(ft<ht),ts@(ft-ht)/30,ts@ft/55,ts@ht/55,
                  cs.max(),np.sum(cs*cs),cs@cand[:,2]/30,meanx/20,meany/20,cs@rel/2,
                  toward_start,abs(toward_start),cell_scores@targets,*targets,
                  *[cell_scores[i]*targets[i] for i in range(4)],-delta[a,4],
                  *(cs@np.minimum(cand[:,7:11],100)/45),float(mass.max())]
        feats.append(features)
    return np.asarray(feats,np.float32)
