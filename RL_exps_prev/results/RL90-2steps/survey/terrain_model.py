"""Estimate service descent from neighborhoods observed on separate training geometries."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
import numpy as np
from policy import HERE,ROOT,MOVES,prior

library=ct.CDLL(str(HERE/"neighborhood.dll"))
ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
floats=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
library.add_terrain.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int]
library.add_terrain.restype=None
library.write_terrain.argtypes=[ct.c_char_p]
library.load_terrain.argtypes=[ct.c_char_p]
library.terrain_votes.argtypes=[ct.c_char_p,*([ct.c_int]*4),ints,ints,ints,floats]
library.terrain_votes.restype=None

def fit(count):
    src=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    rows=[json.loads(s) for s in src.read_bytes().splitlines()[:count]]
    for i,r in enumerate(rows):
        grid=r["grid"];kind=["corridors","branching","loops","rooms"].index(r["family"])
        library.add_terrain("".join(grid).encode(),len(grid[0]),len(grid),kind)
        if (i+1)%100==0:print("maps",i+1,flush=True)
    path=HERE/"terrain.bin";tmp=path.with_suffix(".partial")
    groups=library.write_terrain(os.fsencode(tmp))
    assert groups>0
    tmp.replace(path)
    summary=dict(samples=len(rows),source=str(src.relative_to(ROOT)),slice=[0,count],
                 directions="all shortest neighbors, real train walls with known passages and obstacles",
                 bins=groups,sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
    (HERE/"terrain-fit.json").write_text(json.dumps(summary,indent=2),encoding="utf8");print(summary)

@lru_cache(1)
def loaded():
    if library.load_terrain(os.fsencode(HERE/"terrain.bin"))<=0:raise ValueError("Terrain weights unavailable")
    return True

@lru_cache(4096)
def distribution(v,pair):
    loaded()
    x,y=v.position;w=len(v.memory[0]);ids=prior.sites(v.memory,(x+v.dx,y+v.dy))[1:].copy()
    last=MOVES.index(type(v.last_move)((-v.last_move.value[0],-v.last_move.value[1]))) if v.moved else -1
    obs=np.array([v.fuel_distance,v.repair_distance],np.int32)
    old=np.array([-1 if z is None else z for z in pair],np.int32)
    raw=np.zeros((8,2,12))
    library.terrain_votes("".join(v.memory).encode(),w,len(v.memory),y*w+x,last,ids,obs,old,raw)
    return raw[:,:,:6]/np.maximum(raw[:,:,6:],1.e-12),raw[0,:,6:]

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--maps",type=int,default=1200)
    fit(parser.parse_args().maps)
