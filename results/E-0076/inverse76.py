"""Pure functions of the supplied typed memory, goal offset, position and previous action."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
from maze.interface import Move

DLL=ctypes.CDLL(str(Path(__file__).with_name("prefix76.dll")))
INT=ctypes.c_int;PTR=ctypes.POINTER(INT)
DLL.p76_action.argtypes=[ctypes.c_char_p,*([INT]*6)];DLL.p76_action.restype=INT
DLL.p76_inverse.argtypes=[ctypes.c_char_p,*([INT]*8),PTR,PTR];DLL.p76_inverse.restype=INT
MOVES=tuple(Move)


@lru_cache(maxsize=256)
def snapshot(memory):
    flat="".join(memory).encode("ascii")
    return flat,len(memory[0]),len(memory),sum(flat.count(ch) for ch in (b".",b"#",b"B"))


def args(v):
    m,w,h,known=snapshot(v.memory);x,y=v.position;last=-1 if v.last_move is None else MOVES.index(v.last_move)
    moved=-1 if v.moved is None else int(v.moved)
    return m,w,h,x+y*w,x+v.dx+(y+v.dy)*w,last,moved


def action(v):return DLL.p76_action(*args(v))


def phase2(v):return snapshot(v.memory)[3]>=18


def infer(v,cap=48,ticks=32):
    vals=args(v);m,w,h,p,goal,last,moved=vals
    table=np.zeros((w*h,9),dtype=np.int32);summary=np.zeros(5,dtype=np.int32)
    error=DLL.p76_inverse(*vals,cap,ticks,table.ctypes.data_as(PTR),summary.ctypes.data_as(PTR))
    if error:raise ValueError(("invalid real BlindView for inverse",error,vals[1:]))
    return table,summary


def predict(info,arm):
    arr,s=info;prior=arr[:,0]>0
    mask=prior if arm=="graph" else ((arr[:,2]>0)|(arr[:,3]>0))
    idx=np.flatnonzero(mask);assert len(idx)>0
    raw=np.exp(np.minimum(arr[idx,1],20)/4);w=raw/raw.sum()
    hist=np.zeros(3);vis=np.zeros(2);mandatory=3
    if arm=="graph":
        hist=np.bincount(arr[idx,5],weights=w,minlength=3)
        mandatory=0
    else:
        for i,prob in zip(idx,w):
            r=arr[i];bits=int(r[4]) if r[2] else 0
            if r[3]:bits|=1<<int(r[5])
            kinds=[k for k in range(3) if bits&(1<<k)]
            for k in kinds:hist[k]+=prob/len(kinds)
            for k in range(2):vis[k]+=prob*bool(r[6]&(1<<k))
            mandatory&=int(r[8]) if not r[3] else 0
    return dict(idx=idx,w=w,last=hist,ever=vis,mandatory=mandatory,uncertain=int(arr[idx,3].sum()) if arm=="replay" else 0)
