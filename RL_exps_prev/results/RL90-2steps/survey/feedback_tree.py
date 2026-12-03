"""Compare the expected value of an opening probe across future partially observed forks."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
import numpy as np
from global_atlas import HERE,parent
from composed import correction,late_scores
from rotor_policy import sites

intvec=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
floating=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")


@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"probe_tree.dll"))
    lib.train_probe_routes.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_uint,ct.c_int]
    lib.train_probe_routes.restype=None
    lib.probe_tree_io.argtypes=[ct.c_char_p,ct.c_int]
    lib.probe_tree_io.restype=ct.c_int
    lib.probe_tree_forecast.argtypes=[ct.c_char_p,*([ct.c_int]*5),intvec,intvec,intvec,floating]
    lib.probe_tree_forecast.restype=None
    return lib


@lru_cache(1)
def load():
    lib=native()
    assert lib.probe_tree_io(os.fsencode(HERE/"probe-tree.bin"),0)>0
    return lib


@lru_cache(2048)
def predictions(v,pair):
    x,y=v.position;w=len(v.memory[0]);p=y*w+x
    dx,dy=v.last_move.value if v.moved else (0,0)
    loc=np.array([yy*w+xx for group in sites(v.memory) for xx,yy in group],np.int32)
    result=np.zeros((2,8,7),np.float64)
    load().probe_tree_forecast("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,p+v.dx+w*v.dy,
        loc,np.array([v.fuel_distance,v.repair_distance],np.int32),
        np.array([-1 if d is None else d for d in pair],np.int32),result)
    return result


def options():
    return [(0.,0,0)]+[(gain,limit,mode) for limit in (3,9,99)
                        for gain,mode in ((.8,0),(2.,0),(3.,1),(3.5,2))]


def scores(v,pair,config):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair);gain,limit,mode=config
    stocks=np.array([v.fuel,2*v.health-1]);gauge=np.array([v.fuel_distance,v.repair_distance]);slack=stocks-gauge
    legal=q>-1.e5
    if not gain or legal.sum()<2 or min(slack)>limit:return q,False
    z=predictions(v,pair)
    budget=np.clip(slack//2,0,4)
    priority=-slack/5+.8*np.clip((stocks[::-1]-2*gauge-gauge[::-1])/8,-3,3)
    priority[gauge==0]=-100
    weights=np.exp((priority-priority.max()).clip(-32,0));weights/=weights.sum()
    evidence=z[:,0,5]
    support=np.clip(evidence/(4. if mode==1 else 10.),0,1)
    value=np.stack([z[k,:,budget[k]] for k in range(2)])
    if mode==1:value=.5*value+.5*z[:,:,0]
    if mode==2:
        # Compare the tight and best inherited budgets. A clear probe retains a useful advantage at either.
        value=.40*value+.40*z[:,:,0]+.20*z[:,:,1]
    edge=(value.T@(support*weights))
    base=(q-q[legal].max())/max(.35,float(q[legal].std()))
    return np.where(legal,base+gain*(edge-edge[legal].max()),-1.e6),False


def train(n):
    from clone_wave4 import SOURCE
    rows=SOURCE.read_bytes().splitlines()
    lib=native()
    for i,line in enumerate(rows[:n]):
        row=json.loads(line);g=row["grid"]
        lib.train_probe_routes("".join(g).encode(),len(g[0]),len(g),int(row["geometry"][:8],16)^29113011,26)
        if (i+1)%600==0:print(i+1,flush=True)
    path=HERE/"probe-tree.bin";tmp=path.with_suffix(".building")
    count=lib.probe_tree_io(os.fsencode(tmp),1);assert count>0;tmp.replace(path)
    (HERE/"probe-tree-fit.json").write_text(json.dumps(dict(maps=n,targets_per_map=26,groups=count,
        samples_per_group=144,horizon=7,sha256=sha256(path.read_bytes()).hexdigest()),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--maps",type=int,default=6000);train(p.parse_args().maps)
