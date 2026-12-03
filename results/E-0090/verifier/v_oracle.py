"""V90-AUDIT-1. Independent graph distances, split and acceptance on the true T01 worlds."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from v_math import graph,bfs,admission

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=HERE.parent/"runs"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
sys.path[:0]=[str(HERE.parent),str(ROOT/"results/E-0018"),str(ROOT)]
import placement71


def rows(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def split():
    pin=json.loads((RUN/"split-sha.json").read_bytes())
    assert digest(TRAIN)==pin["banks"]["T01"]=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert digest(DEV)==pin["banks"]["dev"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    prior=set()
    for experiment in ("E-0056","E-0062","E-0071","E-0082"):
        p=ROOT/"results"/experiment/"runs/split.json"
        assert digest(p)==pin["ancestors"][experiment]
        for values in json.loads(p.read_bytes()).values():prior.update(values)
    train={r["name"]:r for r in rows(TRAIN)}
    remaining=[n for n in train if n not in prior]
    names=np.random.default_rng(90000).permutation(remaining).tolist()
    ss=dict(oracle=names[:192],diagnostic=names[192:320],rl=names[320:512])
    assert json.loads((RUN/"split.json").read_bytes())==ss and digest(RUN/"split.json")==pin["split"]
    assert len(set(names[:512]))==512 and not set(names[:512]).intersection(r["name"] for r in rows(DEV))
    return ss,train,pin["split"]


def pi(adj,s):
    points=sorted(adj)
    index={p:i for i,p in enumerate(points)}
    edge=[(i,index[q]) for i,p in enumerate(points) for q in adj[p]]
    xy=np.array(edge).T
    matrix=csr_matrix((np.ones(len(edge),np.uint8),xy),shape=(len(points),)*2)
    distances=shortest_path(matrix,unweighted=True,directed=False,method="D")
    i=index[s]
    radius=distances[:,i,None]
    rank=(distances<radius).sum(axis=1)+(distances[:,:i]==radius).sum(axis=1)
    n=len(points)
    chosen=rank>=n//2
    exact=.23/n+.77*chosen.sum()/(n*(n-n//2))
    k=min(12,n)
    strata=[(a*n//k,(a+1)*n//k) for a in range(k)]
    approx=.23/n+.77*sum((hi-lo)*int(chosen[(lo+hi)//2]) for lo,hi in strata)/(n*(n-n//2))
    return float(exact),float(approx)


def check_case(r,ref):
    grid=r["grid"];w=len(grid[0])
    cells={(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c!="#"}
    symbols={(x,y):grid[y][x] for x,y in cells}
    addr={c:sorted((p for p in cells if symbols[p]==c),key=lambda p:(p[1],p[0])) for c in "ABFR"}
    s,=addr["A"];b,=addr["B"]
    sites=[b,*addr["F"],*addr["R"]]
    kinds=[0]+[1]*len(addr["F"])+[2]*len(addr["R"])
    adj=graph(cells);index=lambda p:w*p[1]+p[0]
    parents={p:bfs(adj,p)[1] for p in [s,*sites[1:]]}
    def leg(start,end):
        order=[end]
        while order[-1]!=start:order.append(parents[start][order[-1]])
        return order[-2::-1] if len(order)>1 else []
    direct=len(leg(s,b))
    board=np.array([[c!="#" for c in line] for line in grid],np.uint8)
    old,facts,*_=placement71.analyze(board,index(s),np.array([index(p) for p in sites],np.int32),np.array(kinds,np.int32),[index(s)])
    positive=bool(facts[0,0]>0 and direct>=10 and np.isfinite(facts[0,1]))
    kept=orders=accepted=0
    for i,j in zip(*np.nonzero(old[0]>0),strict=True):
        arr=[sites[k] for k in (i,j) if k]+[b]
        events=[]
        begin=s
        for end in arr:
            events.extend(symbols[p] for p in leg(begin,end));begin=end
        needed="".join("F" if kinds[k]==1 else "R" for k in (i,j) if k)
        accepted_order=admission(events,direct,needed)[0] and direct>=10 and len(cells)>len(sites)+2
        orders+=1
        if accepted_order:kept+=old[0,i,j];accepted+=1
    exact,approx=pi(adj,s)
    assert orders==ref["old_orders"] and accepted==ref["admitted_orders"] and positive==ref["old_positive"]
    diff=max(abs(exact-ref["pi"]),abs(approx-ref["stratified"]),abs(kept-ref["acceptance"]))
    assert diff<1e-10,(r["name"],diff)
    return dict(name=r["name"],pi=exact,approx=approx,acceptance=float(kept),agreed=diff,
                old_orders=orders,admitted_orders=accepted,positive=bool(positive and kept>0))


if __name__=="__main__":
    ss,train,split_sha=split();refs=rows(RUN/"AM01-oracle.jsonl")
    assert [r["name"] for r in refs]==ss["oracle"]
    checks=[check_case(train[r["name"]],r) for r in refs]
    err=[abs(c["pi"]-c["approx"])/c["pi"] for c in checks]
    pilot=json.loads((RUN/"AM01-summary.json").read_bytes())["timing"]
    assert [r["name"] for r in pilot]==ss["oracle"][:16]
    out=dict(split_sha=split_sha,sizes={k:len(v) for k,v in ss.items()},positive=sum(c["positive"] for c in checks),
             mean_retained=float(np.mean([c["acceptance"] for c in checks])),
             changed_maps=sum(c["acceptance"]<1-1e-10 for c in checks),median_relative=float(np.median(err)),
             p95_relative=float(np.percentile(err,95)),max_diff=max(c["agreed"] for c in checks),
             p95_ms=float(np.percentile([r["ms"] for r in pilot],95)),rows=checks)
    with (HERE/"V90-AUDIT-1-oracle.json").open("x",encoding="utf-8") as file:
        json.dump(out,file,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!="rows"}))
