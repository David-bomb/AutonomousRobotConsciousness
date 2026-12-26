"""Array interface for the two finite populations. No map data is read here."""
from pathlib import Path
import ctypes as ct
import numpy as np

HERE=Path(__file__).resolve().parent
dll=ct.CDLL(str(HERE/"growth73.dll"))
I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
B=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
D=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
dll.grow73.argtypes=[ct.c_int,ct.c_int,I,I,ct.c_int,ct.c_double,ct.c_uint64,B,D,D]
dll.ust73.argtypes=[ct.c_int,ct.c_int,I,I,ct.c_int,ct.c_uint64,B]

def lattice(w,h):
    edges=[]
    for y in range(h):
        for x in range(w):
            i=y*w+x
            if x+1<w:edges.append((i,i+1))
            if y+1<h:edges.append((i,i+w))
    return np.asarray(edges,dtype=np.int32).reshape(-1,2)

def population(n,edges,kind,arm,seed,recent=-1.,k=8):
    trees=np.zeros((k,len(kind)),np.uint8)
    weights=np.zeros(k);diag=np.zeros(7)
    if arm=="G":
        status=dll.grow73(n,len(kind),edges,kind,k,recent,seed,trees,weights,diag)
    elif arm=="U":
        status=dll.ust73(n,len(kind),edges,kind,k,seed,trees)
        if status:
            weights[:]=1/k
            diag[:]=[0,0,0,k,k,k,1/k]
    else:raise ValueError(arm)
    if status<0:raise ValueError(f"Native population error {status}")
    logmass=float(diag[0]) if status and arm=="G" else None
    return trees,weights,dict(alive=bool(status),log_mass=logmass,zero=int(diag[1]),resamples=int(diag[2]),
            min_ess=float(diag[3]),final_ess=float(diag[4]),ancestors=int(diag[5]),max_weight=float(diag[6]))
