"""Reconstruct recorded T00 training observations, then independently label all frontiers."""
import hashlib
import json
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from runs import HERE,ROOT,RUN,shared,t00
from policy_impl import MOVES,geometry
from maze.grid import cell,destination,locations
from maze.levels import Level
from maze.memory import CellMemory
from policy import edges

J=ROOT/"results/E-0020/vision/runs/J01t"
J_SHA="691d20e8ab6f612bf704d68e06db73a6605cba8b022255f9e490c4e52fdd7d41"


def labelled(data,tr):
    level=Level.parse("\n".join([data["name"],f'{data["fuel"]} {data["health"]}',*data["grid"]]))
    full=level.grid
    h=len(full);w=len(full[0]);goal=level.goal[0]+level.goal[1]*w
    encoded=np.frombuffer("".join(full).encode(),np.uint8)
    target=np.r_[goal,np.flatnonzero(encoded==ord("F")),np.flatnonzero(encoded==ord("R"))]
    start,end,s1,s2=edges(h,w)
    valid=(encoded[np.stack((start,end,s1,s2))]!=ord("#")).all(0)
    graph=csr_matrix((np.ones(valid.sum(),np.uint8),(start[valid],end[valid])),shape=(w*h,w*h))
    truth=dijkstra(graph,indices=target,unweighted=True)
    services={q:s for s in "FR" for q in locations(full,s)}
    mem=CellMemory(w,h,services);pos=level.start
    out=[]
    wanted=set(np.linspace(0,len(tr["moves"])-1,min(8,len(tr["moves"])),dtype=int))
    for step,action in enumerate(tr["moves"]):
        x,y=pos
        window=tuple("".join(cell(full,xx,yy) for xx in range(x-1,x+2)) for yy in range(y-1,y+2))
        observed=mem.update(pos,window)
        if step in wanted:
            p=x+y*w
            front,tg,kinds,prefix,mask,need,aux,feat=geometry(observed,p,goal)
            assert np.array_equal(tg,target)
            n=len(front);nt=len(tg);src=np.r_[front,tg]
            true=truth[:,src].T
            known=np.full(true.shape,30000,np.int32)
            known[:n]=prefix[0,front,None]
            known[n+np.arange(nt),np.arange(nt)]=np.minimum(30000,prefix[0,tg])
            exact=(true+known).min(0)
            if not np.array_equal(exact,truth[:,p]):
                raise ValueError(f"{data['name']} step {step}: first-exit identity {exact} != {truth[:,p]}")
            assert np.isfinite(true).all()
            idx=np.arange(len(src)*nt).reshape(-1,nt)
            group=np.broadcast_to(np.arange(nt),true.shape).ravel()
            # Compare frontiers with another frontier of the same target. Landmarks pair among themselves.
            mates=np.concatenate((np.roll(idx[:n],max(1,n//2),axis=0),np.roll(idx[n:],1,axis=0)))
            out.append(dict(x=feat.reshape(-1,84).astype(np.float16),y=true.ravel().astype(np.int16),
                            prefix=known.ravel().astype(np.int16),g=group.astype(np.int32),
                            fr=(idx<n*nt).ravel(),mate=mates.ravel().astype(np.int32),
                            oracle=truth[:,p].astype(np.int16)))
        pos=destination(full,pos,MOVES[int(action)]) or pos
    assert len(tr["moves"])==tr["steps"]
    return out


def save_shard(dest,blocks):
    products=defaultdict(list);nr=ng=0
    for b in blocks:
        for k,arr in b.items():
            shift=nr if k=="mate" else (ng if k=="g" else 0)
            products[k].append(arr+shift if shift else arr)
        nr+=len(b["y"]);ng+=len(b["oracle"])
    arrays={k:np.concatenate(v) for k,v in products.items()}
    np.savez(dest,**arrays)
    return dict(file=dest.name,rows=nr,queries=ng,snapshots=len(blocks),sha256=shared.digest(dest))


def run():
    out=RUN/"E21-L01";out.mkdir(parents=True,exist_ok=False)
    try:
        if shared.digest(J/"ready.json")!=J_SHA:raise ValueError("J01t ready hash")
        bank={r["name"]:r for r in t00()}
        traces={}
        files=sorted(J.glob("shard-*.json"))
        raw={p.name:shared.digest(p) for p in files}
        for p in files:
            for tr in json.loads(p.read_text()):
                assert tr["name"] not in traces and tr["name"] in bank
                traces[tr["name"]]=tr
        chosen=json.loads((J/"sample.json").read_text())
        assert {name:seed for seed,name in chosen}=={n:r["seed"] for n,r in traces.items()}
        by=defaultdict(list)
        for n in traces:by[bank[n]["family"]].append(n)
        def rank(n):return hashlib.sha256(("211701:"+n).encode()).hexdigest()
        assert len(by)==10 and all(len(v)==100 for v in by.values())
        hold=sorted(n for group in by.values() for n in sorted(group,key=rank)[:10])
        fit=sorted(set(traces)-set(hold))
        shared.save(out/"split.json",dict(hold=hold,fit=fit,trace_sha256=raw,ready_sha256=J_SHA,sample_sha256=shared.digest(J/"sample.json")))
        shared.save(out/"input.json",{p.name:shared.digest(p) for p in (HERE/"labels.py",HERE/"policy_impl.py",HERE/"learned.dll",HERE/"protocol.md")})
        products={}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name,ids in (("hold",hold),("fit",fit)):
                info=[]
                order=sorted(ids,key=rank)
                for start in range(0,len(order),20):
                    tasks=pool.map(lambda n:labelled(bank[n],traces[n]),order[start:start+20])
                    blocks=[b for task in tasks for b in task]
                    dest=out/f"{name}-{start//20:03}.npz"
                    info.append(save_shard(dest,blocks))
                    print(name,start,info[-1]["rows"],flush=True)
                products[name]=info
        shared.save(out/"summary.json",dict(shards=products,identity_violations=0,fit_maps=len(fit),hold_maps=len(hold)))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":run()
