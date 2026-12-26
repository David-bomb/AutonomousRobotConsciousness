"""Pool observed shortest-path turn statistics under exact public range and known-wall constraints."""
import ctypes as ct
from functools import lru_cache
import json
import os
import numpy as np
from global_atlas import HERE,parent
from composed import late_scores
from fuel_gate import gate
from fuel_walk_policy import inputs,walks
from maze.interface import Move


def transform(dx,dy,t):
    if t&1:dx,dy=dy,dx
    return (-dx if t&2 else dx,-dy if t&4 else dy)


DIRECTIONS=tuple(move.value for move in Move)
MAPPING=tuple(np.array([DIRECTIONS.index(transform(*move,t)) for move in DIRECTIONS]) for t in range(8))


@lru_cache(256)
def rotations(flat,w,h):
    grid=np.frombuffer(flat,np.uint8).reshape(h,w);arr=[]
    for t in range(8):
        view=grid.T if t&1 else grid
        if t&2:view=view[:,::-1]
        if t&4:view=view[::-1,:]
        arr.append(view.tobytes())
    return arr


def turn_position(pos,w,h,t):
    x,y=pos%w,pos//w
    if t&1:x,y=y,x;w,h=h,w
    if t&2:x=w-1-x
    if t&4:y=h-1-y
    return (y*w+x)


def canonical_effects(flat,w,h,pos,previous,fd,rd,old):
    # Use one canonical public view. Symmetric ties share the same calculation and inverse-map their votes.
    grids=rotations(flat,w,h)
    keys=[(h if t&1 else w,w if t&1 else h,grids[t],turn_position(pos,w,h,t),
           turn_position(previous,w,h,t)) for t in range(8)]
    key=min(keys);width,height,grid,current,prev=key
    out=np.zeros((8,3),float)
    assert learned().grammar_predict(grid,width,height,current,prev,fd,rd,old,out)==1
    return np.mean([out[MAPPING[t]] for t,k in enumerate(keys) if k==key],axis=0)


@lru_cache(1)
def native():
    dll=ct.CDLL(str(HERE/"walk_grammar.dll"))
    dll.grammar_add.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
    dll.grammar_io.argtypes=[ct.c_char_p,ct.c_int]
    dll.grammar_predict.argtypes=[ct.c_char_p]+[ct.c_int]*7+[np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    return dll


@lru_cache(1)
def learned():
    dll=native()
    assert dll.grammar_io(os.fsencode(HERE/"walk-turns.bin"),0)==1
    return dll


@lru_cache(2048)
def effects(v,pair):
    w=len(v.memory[0]);x,y=v.position;p=y*w+x;dx,dy=v.last_move.value if v.moved else (0,0)
    return canonical_effects("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,
        v.fuel_distance,v.repair_distance,-1 if pair[0] is None else pair[0])


def augmented(stats,original):
    return np.column_stack((stats,np.log(np.maximum(stats,1.e-7))/6,original,stats[:,[0]]*original[:,12:17]))


@lru_cache(1)
def ranker():
    with np.load(HERE/"walk-grammar-rank.npz") as d:return d["coef"],d["mean"],d["scale"]


def options():
    return [(0,0,False)]+[(mode,margin,proof) for mode in (1,2,3) for margin,proof in ((0,True),(1,True),(1,False),(3,False))]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,margin,proof=params
    if not mode or not gate(v,margin,proof):return q,late
    possible=walks(v,pair)[:,0]>0;own=q.argmax()
    if not possible.any():return q,late
    stats=effects(v,pair)
    if mode==3:
        base,_,_=inputs(v,pair)
        coef,m,s=ranker()
        z=np.clip((augmented(stats,base)-m)/s,-8,8)@coef[:-1]+coef[-1]
    else:
        probs=stats[:,0] if mode==1 else .5*stats[:,1]+.5*stats[:,2]
        z=np.log(np.maximum(probs,1.e-7))
    best=np.where(possible,z,-1.e9).argmax()
    if possible[own] and z[best]-z[own]<(.85 if mode==3 else 1.5):return q,late
    prior=np.clip((q-q[own])/max(.6,q[q>-1.e5].std()),-5,0)
    return np.where(possible,z+.2*prior,-1.e8),late


def fit_dictionary():
    from clone_wave4 import SOURCE
    dll=native();total=0;seen=set()
    for i,line in enumerate(SOURCE.read_bytes().splitlines()[:4000],1):
        if i<=2400 and (i-1)%7==0:continue
        r=json.loads(line);grid=r["grid"]
        assert r["geometry"] not in seen;seen.add(r["geometry"])
        examples=dll.grammar_add("".join(grid).encode(),len(grid[0]),len(grid))
        assert examples>0
        total+=examples
        if i%500==0:print(i,total,flush=True)
    path=HERE/"walk-turns.bin";tmp=path.with_suffix(".partial")
    assert dll.grammar_io(os.fsencode(tmp),1)==1
    tmp.replace(path)
    from hashlib import sha256
    (HERE/"walk-turns-fit.json").write_text(json.dumps(dict(maps=len(seen),source_rows=4000,excluded_validation=343,examples=total,
        sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size),indent=2),encoding="utf8")


if __name__=="__main__":fit_dictionary()
