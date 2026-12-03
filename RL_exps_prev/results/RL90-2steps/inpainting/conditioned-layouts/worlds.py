from functools import lru_cache
import ctypes as C
import os
import numpy as np
try:
    from .common import HERE,SURVEY,MOVES
    from .conditioning import public_vector
except ImportError:
    from common import HERE,SURVEY,MOVES
    from conditioning import public_vector

MODES=("joint","independent","procedural")
def ptr(a):return C.c_void_p(a.ctypes.data)

@lru_cache(1)
def library():
    dll=C.CDLL(str(HERE/"conditioned.dll"))
    dll.load_tiles.argtypes=[C.c_char_p,C.c_char_p];dll.read_paths.argtypes=[C.c_char_p]
    assert dll.load_tiles(os.fsencode(HERE/"layout-weights.bin"),os.fsencode(HERE/"density.bin"))
    assert dll.read_paths(os.fsencode(SURVEY/"paths.bin"))>0
    dll.conditioned_worlds.argtypes=[C.c_char_p]+[C.c_int]*14+[C.c_uint]+[C.c_void_p]*6
    dll.observed_fastest.argtypes=[C.c_char_p,C.c_int,C.c_int,C.c_void_p]+[C.c_int]*5+[C.c_void_p]
    dll.conditioned_worlds.restype=C.c_int
    return dll

@lru_cache(1)
def family_params():
    with np.load(HERE/"family.npz") as f:return {k:f[k] for k in f.files}

def posterior(v,old):
    p=family_params();x=(public_vector(v,old)-p["mean"])/p["std"]
    h=np.tanh(x@p["w1"].T+p["b1"]);s=h@p["w2"].T+p["b2"];r=np.exp(s-s.max())
    return np.ascontiguousarray(r/r.sum(),np.float64)

def infer(v,old,mode,budget,save=False,seed=6717781,occupancy=None):
    w,h=len(v.memory[0]),len(v.memory);x,y=v.position;p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0);prior=p-dx-dy*w;goal=p+v.dx+w*v.dy
    g=posterior(v,old);votes=np.zeros((9,9));gradient=np.zeros((2,8));stats=np.empty(16,np.int32)
    if occupancy is not None:assert occupancy.dtype==np.int32 and occupancy.flags.c_contiguous and occupancy.shape==(2,7,h,w)
    samples=np.zeros((4,h,w),np.uint8) if save else None
    args=(w,h,p,prior,goal,v.fuel_distance,v.repair_distance,*(-1 if k is None else k for k in old),
          v.fuel,v.health,int(v.last_move is None),budget,MODES.index(mode))
    rc=library().conditioned_worlds("".join(v.memory).encode(),*args,seed,ptr(g),ptr(votes),ptr(gradient),ptr(stats),
                                     ptr(samples) if save else None,ptr(occupancy) if occupancy is not None else None)
    if rc!=1:raise ValueError(f"Generation invariant failed ({rc})")
    assert stats[0]==budget and 0<=stats[6]<=stats[5]<=stats[2]<=stats[1]<=budget
    assert np.all(votes[:,1:]<=votes[:,:1]) and np.all(gradient<=stats[6])
    return votes,gradient,stats,samples

def rates(votes):
    share=np.divide(votes[:,1:],votes[:,:1],out=np.zeros_like(votes[:,1:]),where=votes[:,:1]>0)
    w=np.array([1.,.7,.45,.28,.15,.07])*(votes[:6,0]/(votes[:6,0]+2.))
    robust=w@share[:6]/max(w.sum(),1e-10)
    return share[0],robust

def fastest(grid,p,stock,phase,max_stock=100):
    w=len(grid[0]);h=len(grid)
    sites=[y*w+x for s in "FRB" for y,row in enumerate(grid) for x,c in enumerate(row) if c==s]
    assert len(sites)==5
    loc=np.array(sites,np.int32);out=np.empty(8,np.int32)
    assert library().observed_fastest("".join(grid).encode(),w,h,ptr(loc),p[1]*w+p[0],*stock,phase,max_stock,ptr(out))==1
    return out
