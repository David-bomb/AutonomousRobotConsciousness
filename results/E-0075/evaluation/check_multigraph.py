"""Direct rational summation on the preregistered multigraph, independent of Wilson and determinants."""
from collections import defaultdict,deque
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import exp,prod
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from paths75 import Transfer

EDGES=((0,1),(0,1),(0,2),(1,2))
PATH_IDS=(0,1,2)
def distance(tree):
    adj=defaultdict(list)
    for i in tree:
        u,v=EDGES[i]
        adj[u].append(v)
        adj[v].append(u)
    d={0:0}
    queue=deque([0])
    while queue:
        v=queue.popleft()
        for u in adj[v]:
            if u not in d:
                d[u]=d[v]+1
                queue.append(u)
    return d

def check(conductance):
    weights={}
    for t in combinations(range(4),2):
        if len(distance(t))==3:
            weights[t]=prod(conductance[i] for i in t)
    z=sum(weights.values())
    pi={t:Fraction(w,z) for t,w in weights.items()}
    library=Transfer(3,EDGES,conductance)
    inclusions={}
    max_error=0.
    for n in range(5):
        for s in combinations(range(4),n):
            prob=sum((v for t,v in pi.items() if set(s)<=set(t)),Fraction(0))
            estimate=exp(library.log_probability(s))
            max_error=max(max_error,abs(estimate-float(prob)))
            inclusions[s]=prob
    assert max_error<=1e-8 and inclusions[0,1]==0
    cases=[]
    for q in ((Fraction(1,3),)*3,(Fraction(1,4),Fraction(1,4),Fraction(1,2))):
        assert sum(q)==1
        for r_reading in (None,2,3,4):
            expected={}
            actual=defaultdict(Fraction)
            missed_tie=defaultdict(Fraction)
            for t,prior in pi.items():
                d=distance(t)
                allowed=r_reading is None or d[2]+1==r_reading
                expected[t]=prior if allowed else 0
                nearest=min(d[1],d[2])
                assert nearest==1
                k=int(d[1]==nearest)+int(d[2]==nearest)
                for i in PATH_IDS:
                    if i not in t or not allowed:
                        continue
                    inclusion=inclusions[i,]
                    joint=q[i]*prior/inclusion
                    raw=inclusion/q[i]
                    actual[t]+=joint*raw/k
                    missed_tie[t]+=joint*raw
                assert actual[t]==expected[t]
            cases.append(dict(q=list(map(str,q)),R=r_reading,evidence=str(sum(actual.values())),
                              without_multiplicity=str(sum(missed_tie.values()))))
    return dict(conductances=conductance,tree_count=len(pi),edge_sets=len(inclusions),max_error=max_error,
                inclusion={",".join(map(str,k)):str(v) for k,v in inclusions.items()},cases=cases)
def main():
    out=[check(c) for c in ((1,1,1,1),(1,2,3,5))]
    assert out[0]["cases"][1]["evidence"]=="3/5" and out[0]["cases"][1]["without_multiplicity"]=="1"
    result=dict(cases=out,production_sha256=sha256((BR/"paths75.py").read_bytes()).hexdigest())
    with (HERE/"F75-M.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print("treewise equal in",sum(len(c["cases"])*c["tree_count"] for c in out),"comparisons, max determinant error",max(c["max_error"] for c in out))
if __name__=="__main__":
    main()
