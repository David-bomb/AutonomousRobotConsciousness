"""Learned feature vectors and matched physical action votes on proposed complete mazes."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from global_atlas import HERE

INT=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
DOUBLE=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
BYTE=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")


@lru_cache(1)
def lib():
    dll=ct.CDLL(str(HERE/"layout_density.dll"))
    dll.read_paths.argtypes=[ct.c_char_p];assert dll.read_paths(os.fsencode(HERE/"paths.bin"))>0
    dll.dfs_logprob.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,DOUBLE]
    dll.density_features.argtypes=[ct.c_char_p]+[ct.c_int]*6+[DOUBLE,INT]
    dll.draw_worlds.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,DOUBLE,INT,BYTE,INT,ct.c_int,ct.c_int]
    return dll


def evidence(v,pair):
    w=len(v.memory[0]);h=len(v.memory);p=v.position[1]*w+v.position[0]
    dx,dy=v.last_move.value if v.moved else (0,0)
    return ("".join(v.memory).encode(),w,h,p,p-dx-w*dy,p+v.dx+w*v.dy,v.fuel_distance,v.repair_distance,
            *(-1 if x is None else x for x in pair),v.fuel,v.health)


def draw(args,n=8):
    _,w,h,*_=args
    maps=np.zeros((n,w*h),np.uint8);styles=np.zeros(n,np.int32);stats=np.zeros(7,np.int32);votes=np.zeros((6,9))
    assert lib().draw_worlds(*args,128,291136201,votes,stats,maps,styles,n,0)==1
    return [(m.tobytes(),int(s)) for m,s in zip(maps[:stats[2]],styles)],stats


def descriptor(grid,args):
    mem,w,h,p,_,_,df,dr,_,_,f,hp=args
    x=np.zeros(48);v=np.zeros((2,8),np.int32)
    n=lib().density_features(grid,w,h,p,f,hp,1,x,v);assert n==37
    public=np.array([min(1,(w+h)/74),min(1,df/35),min(1,dr/35),min(1,max(0,f-df)/12),
                     min(1,max(0,2*hp-dr)/16),1-mem.count(b"?")/len(mem)])
    return np.asarray(x[:n],np.float32),public.astype(np.float32),v.astype(np.uint8)


def design(x,public,dfs):
    indices=[0,1,2,4,6,9,25,28,33]
    if dfs:indices+= [35,36]
    interaction=x[:,indices,None]*public[:,None,:]
    return np.concatenate([x if dfs else x[:,:35],interaction.reshape(len(x),-1)],axis=1)


def ratios(x,public,parameters,dfs,temperature=.5):
    a=design(x,public,dfs);mean,scale,coef,bias=parameters
    logits=(((a-mean)/scale).clip(-5,5)@coef+bias)*temperature
    return np.exp((logits-logits.max()).clip(-4,0))


@lru_cache(1)
def fitted():
    with np.load(HERE/"density-ratios.npz") as data:
        return [tuple(data[f"{j}_{k}"].copy() for k in ("mean","scale","coef","bias")) for j in range(2)]


@lru_cache(1024)
def votes(v,pair):
    args=evidence(v,pair);layouts,stats=draw(args)
    if not layouts:return np.zeros((3,8)),0
    rows=[descriptor(flat,args) for flat,_ in layouts]
    shapes,pub,masks=(np.asarray(part) for part in zip(*rows))
    return proposed_scores(shapes,pub,masks),int(stats[2])


def proposed_scores(shapes,pub,masks):
    mask=masks.mean(1)
    weights=[np.ones(len(shapes)),*(ratios(shapes,pub,p,bool(j)) for j,p in enumerate(fitted()))]
    return np.asarray([(w@mask)/w.sum() for w in weights])
