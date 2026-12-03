"""Observations use 0 unknown, 1 wall, 2 road. Sampling never receives a hidden map."""
import ctypes as ct
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
dll=ct.CDLL(str(HERE/"rings88.dll"))
def ptr(t):return np.ctypeslib.ndpointer(t,flags="C_CONTIGUOUS")
ui8=ptr(np.uint8);integer=ct.c_int
dll.rings88.argtypes=[integer,integer,ui8,integer,integer,integer,integer,ct.c_uint64,ui8,ptr(np.float64),ptr(np.int32),ptr(np.int32)]
dll.paths88.argtypes=[integer,integer,integer,ui8,integer,ptr(np.int16),ui8,ui8]
def draw(obs,mode,seed,k=16,cap=768,fixture=-1):
    if mode not in "IJ" or len(mode)!=1:raise ValueError(mode)
    h,w=obs.shape
    if w<2 or h<2 or max(w,h)>64:return None,dict(reason="size",states=[],mass=None,root_mass=None)
    arr=np.zeros((k,h,w),np.uint8);m=np.zeros(4);states=np.zeros(4,np.int32);frames=np.zeros(k,np.int32)
    result=dll.rings88(w,h,obs,int(mode=="J"),k,cap,fixture,seed,arr,m,states,frames)
    if result<0:raise ArithmeticError(f"Geometry kernel {result}")
    d=dict(reason={0:"incompatible",1:"drawn",2:"budget"}[result],states=states.tolist(),
           mass=float(m.sum()) if result!=2 else None,root_mass=m.tolist() if result!=2 else None)
    if result!=1:return None,d
    d.update(frames=frames.tolist(),distinct=len({a.tobytes() for a in arr}))
    return arr,d
def paths(arr,pos):
    k,h,w=arr.shape;dist=np.empty((k,h*w),np.int16)
    first=np.zeros((k,h*w),np.uint8);connected=np.zeros(k,np.uint8)
    code=dll.paths88(w,h,k,arr,pos,dist,first,connected)
    if code:raise ArithmeticError(f"Path kernel {code}")
    return dist,first,connected.astype(bool)

