"""Recompute late survey scores for public frontiers that can see a relevant unknown component."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from composed import correction,departure,late_scores
from global_atlas import HERE,parent
from release_phase import fields,inferred,observed_pair


@lru_cache(1)
def native():
    dll=ct.CDLL(str(HERE/"exit_frontiers.dll"))
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    doubles=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    byte=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    dll.frontier_cells.argtypes=[ct.c_char_p]+[ct.c_int]*4+[byte]
    dll.frontier_survey.argtypes=[ct.c_char_p]+[ct.c_int]*6+[byte,ct.c_int,doubles,ints]
    return dll


@lru_cache(256)
def cells(raw,w,h,pos,goal):
    out=np.zeros(w*h,np.uint8)
    connected=native().frontier_cells(raw,w,h,pos,goal,out)
    return bool(connected),out


def measure(v,pair,audit=False):
    q=parent().adjust(v,pair);own=int(q.argmax());policy=departure(1)
    base=late_scores(v,pair,1)
    if base is None or not observed_pair(v.memory):return (own,own,own),{}
    w=len(v.memory[0]);h=len(v.memory);pos=v.position[0]+w*v.position[1];goal=pos+v.dx+w*v.dy
    raw="".join(v.memory).encode("ascii");connected,labels=cells(raw,w,h,pos,goal)
    if connected:return (own,own,own),dict(connected=True)
    results=[];counts=[]
    for mode in (0,1,2):
        if mode==0 and not audit:results.append(own);continue
        def feature(prior):
            memory=inferred(v.memory,goal) if prior else raw
            x=np.zeros((8,14));s=np.zeros(4,np.int32)
            count=native().frontier_survey(memory,w,h,pos,goal,v.fuel,v.health,labels,mode,x,s)
            if mode==0:
                y,st=fields(v,prior);assert np.array_equal(x,y) and np.array_equal(s,st)
            return x,s,count
        x,s,n=feature(False)
        if policy.prior and not s[0]:
            xx,ss,nn=feature(True)
            if ss[0] or not s[2]:x,s,n=xx,ss,nn
        counts.append(n)
        if not x.any():results.append(own);continue
        scores=x@policy.w[0 if s[0] else 1 if s[2] else 2]
        scores[(s[3]&(1<<np.arange(8)))==0]=-1e9
        if mode==0:assert np.array_equal(scores,base)
        results.append(int(correction().adjust(v,pair,scores,True).argmax()))
    assert results[0]==own
    return tuple(results),dict(connected=False,frontiers=counts,unknown=int(raw.count(b"?")),
                               strict=int(np.sum(labels&1)),focused=int(np.sum((labels&2)>0)))
