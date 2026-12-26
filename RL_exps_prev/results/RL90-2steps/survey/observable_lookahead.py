"""Compute ordinary-observation constrained action values across sampled, gauge-compatible layouts."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from global_atlas import HERE

INT=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")


@lru_cache(1)
def library():
    dll=ct.CDLL(str(HERE/"observable_lookahead.dll"))
    dll.look_known.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,INT]+[ct.c_int]*4+[INT]
    dll.look_public.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,INT,INT]
    dll.read_paths.argtypes=[ct.c_char_p]
    assert dll.read_paths(os.fsencode(HERE/"paths.bin"))>0
    return dll


def fixed(boards,p,f,h,phase):
    b=boards[0];points=np.asarray([*b.points["F"],*b.points["R"],b.goal],np.int32)
    layouts="".join(b.tiles for b in boards).encode()
    out=np.zeros((3,8),np.int32)
    assert library().look_known(layouts,len(boards),b.width,b.height,points,p,f,h,phase,out)==1
    assert (np.diff(out,axis=0)<=0).all()
    return out


@lru_cache(1024)
def sample(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n=128):
    out=np.zeros((3,8),np.int32);stats=np.zeros(7,np.int32)
    assert library().look_public(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n,291136201,out,stats)==1
    assert (np.diff(out,axis=0)<=0).all()
    return out,stats
