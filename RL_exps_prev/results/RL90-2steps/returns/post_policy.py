"""Counterfactual return residual from conditioned hypothetical path completions."""
import ctypes as ct
from functools import lru_cache
import json
import os
from structured import HERE, CAUT, MOVES, mission_bands, viable, np

@lru_cache(maxsize=1)
def kernel():
    folder=HERE/"posterior-assets"
    if not (folder/"paths.bin").exists():
        folder=HERE.parent/"survey"
    raw=ct.CDLL(str(folder/"posterior.dll"))
    raw.read_paths.argtypes=[ct.c_char_p]
    if raw.read_paths(os.fsencode(folder/"paths.bin"))<=0:
        raise ValueError("Cannot load the registered train-only path dictionary")
    ivec=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    raw.posterior.argtypes=[ct.c_char_p,*([ct.c_int]*4),ivec,ivec,ivec,*([ct.c_int]*3),
                            np.ctypeslib.ndpointer(np.float64)]
    raw.posterior.restype=None
    return raw

@lru_cache(maxsize=768)
def latent(v,hist):
    x,y=v.position
    w=len(v.memory[0])
    p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    ids=CAUT.sites(v.memory,(x+v.dx,y+v.dy))
    ids=np.asarray([*ids[1:],ids[0]],np.int32)
    now=np.asarray([v.fuel_distance,v.repair_distance],np.int32)
    prior=np.asarray([-1 if d is None else d for d in hist],np.int32)
    z=np.zeros((8,16))
    kernel().posterior("".join(v.memory).encode(),w,len(v.memory),p,p-dy*w-dx,
                       ids,now,prior,v.fuel,v.health,48,z)
    return z

@lru_cache(maxsize=1)
def prior_weights():
    return np.asarray(json.loads((HERE/"spatialq3.json").read_bytes())["weights"],np.float32)

@lru_cache(maxsize=768)
def features(v,hist,own):
    x,l=mission_bands(v,hist,True)
    q=x@prior_weights()
    d=np.asarray([v.fuel_distance,v.repair_distance])
    stock=np.asarray([v.fuel,2*v.health-1])
    slack=np.where(d>0,stock-d,1000)
    active=(slack.min()<=15 and (q[l].max()-q[own]>.18 or (slack.min()<=3 and l.sum()>=3)))
    width=18
    extra=np.zeros((8,width),np.float32)
    if active:
        z=latent(v,hist)
        confidence=.2+.8*np.sqrt(z[0,11])
        direct=(d<=stock)&(d<stock[::-1])
        safe=(2*d+d[::-1]<=stock[::-1])&direct
        must=d[::-1]>stock
        priority=(slack[::-1]-slack)/8 + 2.5*(safe.astype(float)-safe[::-1]) + 3.0*(must.astype(float)-must[::-1])
        priority=np.clip(priority,-8,8)
        alpha=np.exp(priority-priority.max())
        alpha/=alpha.sum()
        cols=[z[:,3],z[:,4],z[:,5],z[:,10],z[:,2],z[:,13],
              z[:,:2]@alpha,z[:,8:10]@alpha,z[:,6:8]@alpha]
        cols+= [col*confidence for col in cols]
        extra=np.stack(cols,1).astype(np.float32)
    return q,extra,l,active

@lru_cache(maxsize=48)
def head(cfg):
    file,_,mode=cfg.partition("@")
    pack=json.loads((HERE/file).read_bytes())
    weights=np.asarray(pack["weights"],np.float32)
    threshold=float(mode or pack["threshold"])
    def score(v,hist,own):
        q,x,legal,_=features(v,hist,own)
        val=q+x@weights
        val[own]+=threshold
        val[~legal]=-1.e9
        poss=viable(v,hist)
        if (poss&legal).any():
            val[~poss]=-1.e9
        return val
    return score
