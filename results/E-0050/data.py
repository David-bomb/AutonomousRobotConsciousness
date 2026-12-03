"""Reconstruct E47 public snapshots and label door groups on T01 only."""
from collections import defaultdict
import hashlib
import json
from common import (TRAIN,INDEX,SPLIT,J01,BlindView,MOVES,initialise,bank,sha,verify,start,write,append)
from frontier import scene,road_graph,N_FEATURES
from guard_base import GuardedPolicy
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components,dijkstra

SYMBOL=np.array(list(" ?#.FRB"),dtype="U1")


def decode(source,i):
    mem=tuple("".join(row) for row in SYMBOL[source["memory"][i]])
    win=tuple("".join(row) for row in SYMBOL[source["window"][i]])
    x,y,dx,dy,f,r,a,m=map(int,source["observation"][i])
    return BlindView(mem,win,(x,y),dx,dy,None if f<0 else f,None if r<0 else r,
                     MOVES[a] if a>=0 else None,bool(m) if m>=0 else None)


def label(state,raw):
    n=len(state.doors)
    truth=np.zeros((4,3),float)
    overlap=np.zeros((4,4),int)
    if not n:
        return truth,overlap
    passable=raw!=ord("#")
    ext=passable & ~state.component
    if state.target!=state.goal:
        ext[state.goal]=False
    g=road_graph(state.shape,passable,ext)
    _,labels=connected_components(g,directed=False)
    sizes=np.bincount(labels[ext],minlength=len(ext))
    dt=dijkstra(g,indices=state.target,unweighted=True)
    reached=[]
    for i,door in enumerate(state.doors):
        valid=ext[door.v]
        candidates=door.v[valid]
        ids=set(labels[candidates].tolist())
        reached.append(ids)
        if len(candidates) and np.isfinite(dt[candidates]).any():
            offset=int(np.flatnonzero(door.u==door.anchor)[0])
            approach=np.abs(np.arange(len(door.u))-offset)[valid]
            truth[i,0]=1
            truth[i,1]=(approach+1+dt[candidates]).min()
        else:
            count=len(door.u)+sum(sizes[c] for c in ids)
            truth[i,2]=2*(count-1)
    for i in range(n):
        for j in range(i):
            overlap[i,j]=overlap[j,i]=sum(sizes[c] for c in reached[i]&reached[j])
    return truth,overlap


def main():
    out=start("FR01D",dict(seed=50001,points=5))
    data={r["name"]:r for r in bank(TRAIN)}
    verify(SPLIT)
    role=json.loads(SPLIT.read_bytes())
    indexed={r["name"]:r for r in bank(INDEX)}
    by=defaultdict(list)
    for name,row in indexed.items():
        assert row["role"]==role[name] and row["family"]==data[name]["family"]
        by[(row["family"],role[name])].append(name)
    partition=defaultdict(list)
    for (family,k),names in sorted(by.items()):
        names.sort(key=lambda s:hashlib.sha256(("50001/"+s).encode()).hexdigest())
        partition[k]+=names[:dict(fit=60,tune=10,held=15)[k]]
    assert sorted(map(len,partition.values()))==[100,150,600]
    assert len(set(sum(partition.values(),[])))==850
    write(out/"split.json",partition)
    base=initialise(50002)
    report={}
    for subset in ("fit","tune","held"):
        pub=defaultdict(list);lab=defaultdict(list)
        for m,name in enumerate(partition[subset]):
            idx=indexed[name];path=J01/idx["observed"]
            assert sha(path)==idx["xsha"]
            row=data[name]
            raw=np.frombuffer("".join(row["grid"]).encode("ascii"),np.uint8)
            guard=GuardedPolicy(base.guard)
            with np.load(path) as b:
                observed={k:b[k] for k in ("memory","window","observation")}
            times=np.unique(np.linspace(0,idx["samples"]-1,min(5,idx["samples"]),dtype=int))
            for t in times:
                v=decode(observed,t)
                gx,prior,_,target=guard.inputs(v)
                with torch.inference_mode():
                    base_action=int(base.guard(torch.from_numpy(gx),torch.from_numpy(prior)).argmax())
                st=scene(v,target);n=len(st.doors)
                append(out/"doors.jsonl",dict(name=name,subset=subset,step=int(t)*4,source=idx["observed"],
                       xsha=idx["xsha"],origin=st.origin,target=int(target),active=st.active,
                       groups=[dict(u=d.u.tolist(),v=d.v.tolist(),anchor=d.anchor,
                                    normal=d.direction,first=int(d.first)) for d in st.doors]))
                y,overlap=label(st,raw)
                x=np.zeros((4,N_FEATURES),np.float32);x[:n]=st.features
                first=np.full(4,-1,np.int8)
                first[:n]=[d.first for d in st.doors]
                dist=np.zeros((5,4),np.float32)
                if n:
                    dist[:n,:n]=st.dist[:-1];dist[4,:n]=st.dist[-1]
                for k,val in dict(x=x,dist=dist,n=n,m=m,t=int(t)*4,active=st.active,
                                  target=target,first=first,base=base_action,penalty=2*sum(st.shape)).items():
                    pub[k].append(val)
                lab["labels"].append(y);lab["overlap"].append(overlap)
        public=out/(subset+"-public.npz");labels=out/(subset+"-teacher.npz")
        np.savez_compressed(public,**{k:np.asarray(v) for k,v in pub.items()})
        np.savez_compressed(labels,**{k:np.asarray(v) for k,v in lab.items()})
        report[subset]=dict(maps=len(partition[subset]),views=len(pub["n"]),groups=int(sum(pub["n"])),
                           active=sum(pub["active"]),xsha=sha(public),ysha=sha(labels))
        append(out/"progress.jsonl",dict(subset=subset,**report[subset]))
    write(out/"result.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
