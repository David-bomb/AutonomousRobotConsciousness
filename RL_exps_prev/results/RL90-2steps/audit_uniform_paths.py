"""Compare the exact direction masses to independent enumeration of complete small trees."""
from collections import Counter,deque
from itertools import combinations
import random
import sys
import numpy as np
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from uniform_tree_paths import Forest,Unsupported


def all_trees(nx,ny):
    w,h=2*nx+1,2*ny+1
    nodes={y*w+x for y in range(1,h,2) for x in range(1,w,2)}
    gates={p+d for p in nodes for d in (1,w) if p+2*d in nodes and (d!=1 or p//w==(p+2*d)//w)}
    rows=[]
    for doors in combinations(gates,len(nodes)-1):
        roads=frozenset(nodes|set(doors));start=min(nodes);seen={start};todo=[start]
        for p in todo:
            for dx in (-w,1,w,-1):
                q=p+dx
                if q in roads and q not in seen:seen.add(q);todo.append(q)
        if len(seen)==len(roads):rows.append(roads)
    return w,h,sorted(nodes),sorted(gates),rows


def field(roads,goals,w):
    d=dict.fromkeys(goals,0);queue=deque(goals)
    while queue:
        p=queue.popleft()
        for step in (-w,1,w,-1):
            q=p+step
            if q in roads and q not in d:d[q]=d[p]+1;queue.append(q)
    return d


def audit():
    results=[];rng=random.Random(291147211)
    for nx,ny in ((3,2),(3,3),(4,3)):
        w,h,nodes,doors,mazes=all_trees(nx,ny);counts=Counter();error=0.
        for j in range(200):
            truth=rng.choice(mazes);sites=rng.sample(nodes,3)
            p=rng.choice(sorted(truth-set(sites)))
            known={p:True,**{q:True for q in sites}}
            for q in rng.sample(doors,rng.randint(0,len(doors)//3)):known[q]=q in truth
            prev=p
            if j%3==0:
                ns=[p+step for step in (-w,1,w,-1) if p+step in truth]
                prev=rng.choice(ns);known[prev]=True
            raw=bytearray(b"?"*(w*h))
            for q,road in known.items():raw[q]=46 if road else 35
            for q in sites[:2]:raw[q]=ord("F")
            raw[sites[2]]=ord("B")
            real=field(truth,sites[:2],w);fd=real[p];old=real[prev] if prev!=p else None
            forest=Forest(raw,w,h,sites[-1])
            try:mass,n=forest.query(p,prev,fd,old)
            except Unsupported:counts["unsupported"]+=1;continue
            # Use the same topological lower bound as the model, then enumerate all physical trees independently.
            from uniform_tree_paths import traverse
            ds=[traverse(forest.optimistic,q)[0] for q in sites[:2]]
            idx=next(i for i in range(2) if ds[i][p]<=fd)
            condition_prev=old is not None and ds[1-idx][prev]>old
            total=0;values=np.zeros(8)
            for roads in mazes:
                if any((q in roads)!=yes for q,yes in known.items()):continue
                total+=1;d=field(roads,sites[:2],w)
                if d[p]!=fd or (condition_prev and d[prev]!=old):continue
                for a,step in enumerate((-w,1,w,-1)):
                    if d.get(p+step,10000)==fd-1:values[a]+=1
            expected=values/total
            difference=float(abs(mass-expected).max());error=max(error,difference)
            assert difference<1e-10,(nx,ny,sites,p,old,mass,expected)
            counts["compared"]+=1;counts["multiple_first_moves"]+=int((mass>0).sum()>1)
            counts["unequal_path_weights"]+=int(not np.allclose(mass/mass.sum(),n/n.sum()))
            counts["previous_conditioned"]+=int(condition_prev)
        results.append(dict(lattice=[nx,ny],trees=len(mazes),counts=counts,max_error=error))
    assert sum(r["counts"]["multiple_first_moves"] for r in results)>0
    assert sum(r["counts"]["unequal_path_weights"] for r in results)>0
    put(SURVEY/"uniform-tree-path-audit.json",encode(dict(results=results,plan=digest(HERE/"uniform-tree-path-plan.json"),
                                                        source=digest(SURVEY/"uniform_tree_paths.py"))))
    print(results,flush=True)


if __name__=="__main__":audit()
