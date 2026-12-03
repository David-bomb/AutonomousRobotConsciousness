"""Calibrate on the actual binary32 lattice, including non-strict and coincident crossings."""
from collections import defaultdict
import math
import numpy as np
B=np.float32(.8)
CAP=np.float32(4096.)
U=2.**-24
def bits(x):return int(np.asarray(x,dtype=np.float32).view(np.uint32))
def value(b):return float(np.asarray(b,dtype=np.uint32).view(np.float32))
def logits(delta,g,ids,c):
    out=np.full(8,-np.inf,np.float32)
    scaled=np.multiply(delta[ids],np.float32(c),dtype=np.float32)
    out[ids]=scaled
    out[g]=np.add(out[g],B,dtype=np.float32)
    return out
def block(delta,g,ids,sign,bb):
    t=bb.view(np.float32)
    cs=np.multiply(t,np.float32(sign),dtype=np.float32)
    z=np.multiply(cs[:,None],delta[ids][None,:],dtype=np.float32)
    j=int(np.flatnonzero(ids==g)[0]);z[:,j]=np.add(z[:,j],B,dtype=np.float32)
    best=z.max(axis=1)
    return ids[z.argmax(axis=1)],(z==best[:,None]).sum(axis=1)>1
def intervals(delta,g,ids,sign):
    if not np.isfinite(delta[ids]).all():raise ValueError("Nonfinite residual")
    alt=ids[ids!=g];signed=sign*delta.astype(np.float64)
    gap=float(signed[alt].max()-signed[g]);m=float(np.abs(delta[ids]).max())
    cap=float(CAP);sub=2.**-149;e0=4*U*float(B)+8*sub;e1=4*U*(m+sub)
    base=dict(g=g,sign=sign,gap=gap,ideal=float(B)/gap if gap>0 else None)
    if gap<=0 and float(np.spacing(np.float32(cap*m)))<float(B):
        return dict(**base,events=[],ties=[],actions=[],band=None,scanned=0)
    if gap+e1<=0:return dict(**base,events=[],ties=[],actions=[],band=None,scanned=0)
    lo=(float(B)-e0)/(gap+e1)
    if lo>cap:return dict(**base,events=[],ties=[],actions=[],band=None,scanned=0)
    hi=min(cap,(float(B)+e0)/(gap-e1)) if gap>e1 else cap
    a=max(0,bits(max(0.,lo))-2);b=min(bits(CAP),bits(hi)+2)
    events=[];ties=[];actions=[];last=False;last_tie=False;last_action=g
    for start in range(a,b+1,32768):
        bs=np.arange(start,min(b+1,start+32768),dtype=np.uint32)
        chosen,tie=block(delta,g,ids,sign,bs);sw=(chosen!=g)
        for k in np.flatnonzero(sw!=np.r_[last,sw[:-1]]):events.append([int(bs[k]),int(sw[k])-int(not sw[k])])
        for k in np.flatnonzero(tie!=np.r_[last_tie,tie[:-1]]):ties.append([int(bs[k]),bool(tie[k])])
        for k in np.flatnonzero(chosen!=np.r_[last_action,chosen[:-1]]):actions.append([int(bs[k]),int(chosen[k])])
        last,last_tie,last_action=bool(sw[-1]),bool(tie[-1]),int(chosen[-1])
    if b<bits(CAP) and not last:raise ArithmeticError("Upper crossing bound violated")
    return dict(**base,events=events,ties=ties,actions=actions,band=[a,b],scanned=b-a+1)
def calibrate(records):
    answer={};curves={};hist={}
    for sign,prefix in ((1,"P"),(-1,"N")):
        changes=defaultdict(int);hist[prefix]=[]
        for name,delta,g,ids in records:
            trace=intervals(delta,g,ids,sign);hist[prefix].append(dict(name=name,**trace))
            for b,d in trace["events"]:changes[b]+=d
        n=0;points=[(0,0)]
        for b,d in sorted(changes.items()):
            n+=d
            if d:points.append((b,n))
        if not records:raise ValueError("No distinguishable calibration roots")
        curves[prefix]=points
        for pct in (5,15,30):
            b,v=min(points,key=lambda x:(abs(100*x[1]-pct*len(records)),x[1],x[0]))
            c=sign*value(b);verified=sum(int(logits(d,g,ids,c).argmax())!=g for _,d,g,ids in records)
            if verified!=v:raise AssertionError("Native decision differs from count curve")
            answer[f"{prefix}{pct:02}"]=dict(c=c,abs_bits=b,count=v,n=len(records),pct=pct,rate=v/len(records),
                   target_exact=100*v==pct*len(records),minimum=min(t for _,t in points),maximum=max(t for _,t in points))
    return answer,curves,hist
