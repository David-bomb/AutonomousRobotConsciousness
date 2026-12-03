"""Two matched-sample estimates, with and without compulsory first refuelling."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from global_atlas import HERE

@lru_cache(1)
def library():
    dll=ct.CDLL(str(HERE/"first_capacity.dll"))
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    dll.read_paths.argtypes=[ct.c_char_p];assert dll.read_paths(os.fsencode(HERE/"paths.bin"))>0
    dll.before_fuel.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ints,ints,ct.c_int,ct.c_int,
                              np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")]
    dll.paired_before_fuel.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,
            np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS"),ints]
    return dll

def full(b,queries,capacity):
    out=np.zeros((len(queries),9),np.uint8);q=np.asarray(queries,np.int32)
    marks=np.array([*b.points["F"],*b.points["R"],b.goal],np.int32)
    assert library().before_fuel(b.tiles.encode(),b.width,b.height,marks,q,len(q),capacity,out)==1
    return out

@lru_cache(1024)
def sample(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n=128):
    votes=np.zeros((2,9));stats=np.zeros(3,np.int32)
    assert library().paired_before_fuel(memory,w,h,p,prev,goal,fd,rd,pf,pr,fuel,hp,n,291136201,votes,stats)==1
    assert np.all(votes[1]<=votes[0])
    return votes,stats
