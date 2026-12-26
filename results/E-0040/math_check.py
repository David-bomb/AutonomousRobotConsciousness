"""PH-MATH checks cell grids with independent integer BFS, without simulation."""
from collections import deque
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/"results/E-0018")]
from policy_impl import BlindView,path_features

MOVE=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
OUT=HERE/"runs"


def oracle(rows,p,k):
    h,w=len(rows),len(rows[0])
    roots=[(x,y) for y,row in enumerate(rows) for x,ch in enumerate(row) if ch==k]
    d={v:0 for v in roots}
    ways={v:1 for v in roots}
    q=deque(roots)
    def neighbors(v):
        x,y=v
        for i,(dx,dy) in enumerate(MOVE):
            xx,yy=x+dx,y+dy
            if 0<=xx<w and 0<=yy<h and "#" not in (rows[yy][xx],rows[yy][x],rows[y][xx]):
                yield i,(xx,yy)
    while q:
        v=q.popleft()
        for _,n in neighbors(v):
            if n not in d:
                d[n]=d[v]+1
                ways[n]=0
                q.append(n)
            if d[n]==d[v]+1:
                ways[n]+=ways[v]
    counts=[0]*8
    dist=d.get(p)
    if dist:
        for i,n in neighbors(p):
            if d.get(n)==dist-1:
                counts[i]=ways[n]
    return dist,counts


def call(grid,p,ds):
    goal=next(((x,y) for y,r in enumerate(grid) for x,c in enumerate(r) if c=="B"),p)
    # The kernel reads only memory, position, goal and the two readings.
    view=BlindView(tuple(grid),("###","...","###"),p,goal[0]-p[0],goal[1]-p[1],*ds,None,None)
    return path_features(view,-1)


def main():
    cases=[("marginal-pair",("A.?F.R",".##...","...B.."),(0,0)),
           ("tied-and-none",("F.A.F","#####","R...B"),(2,0)),
           ("at-station",("F..R",),(0,0)),
           ("diagonal",("A#",".F"),(0,0)),
           ("empty-services",("A..","?.B"),(0,0)),
           ("multiple-detours",("F.??..R",".#.#.#.","?..A.?.",".?..?#.","R.??..F"),(3,2))]
    results=[]
    tested=0
    non_dag=0
    for label,grid,p in cases:
        unknown=[(x,y) for y,r in enumerate(grid) for x,c in enumerate(r) if c=="?"]
        allowed={}
        for bits in product(".#",repeat=len(unknown)):
            rows=[list(r) for r in grid]
            for (x,y),b in zip(unknown,bits):
                rows[y][x]=b
            vals=[oracle(rows,p,k) for k in "FR"]
            ds=tuple(v[0] for v in vals)
            supports=allowed.setdefault(ds,np.zeros((2,8),bool))
            supports|=np.array([v[1] for v in vals])>0
        readings=list(product(*(set([None,0,1,3,7]+[d[k] for d in allowed]) for k in (0,1))))
        for ds in readings:
            x,m=call(grid,p,ds)
            assert np.isfinite(x).all()
            joint=x[:,:,10]>0
            permitted=allowed.get(ds,np.zeros((2,8),bool))
            assert not (joint&~permitted).any(),(label,ds,joint,permitted)
            assert (not joint.any() and not m[9]) or ds in allowed
            if not m[10] and m[9]:
                non_dag+=1
            if m[10] and ds in allowed:
                assert np.array_equal(joint,permitted)
            tested+=1
        results.append(dict(case=label,completions=2**len(unknown),
                            allowed=[dict(readings=k,first_moves=v.tolist()) for k,v in allowed.items()]))
    large=["."*125 for _ in range(66)]
    large[-1]=large[-1][:-1]+"F"
    d,counts=oracle(large,(0,0),"F")
    f,m=call(large,(0,0),(d,None))
    expected=np.asarray([v/sum(counts) for v in counts])
    assert m[10] and sum(counts)>2**63 and np.allclose(f[0,:,10],expected,atol=1.e-6)
    assert non_dag>0
    return dict(cases=results,reading_pairs=tested,general_mode_witness_cases=non_dag,
                large_count=str(sum(counts)),large_mass_error=float(abs(expected-f[0,:,10]).max()))


if __name__=="__main__":
    with (OUT/"PH-MATH-started.json").open("x",encoding="utf-8") as file:
        json.dump(dict(start=time.time(),kernel=hashlib.sha256((HERE/"path_kernel.dll").read_bytes()).hexdigest()),file)
    try:
        result=main()
        (OUT/"PH-MATH-result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("checked pairs",result["reading_pairs"],"general witnesses",result["general_mode_witness_cases"])
    except BaseException:
        (OUT/"PH-MATH-failed.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
