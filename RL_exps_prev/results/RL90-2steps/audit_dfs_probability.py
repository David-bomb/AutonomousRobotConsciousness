"""Test the closed-form DFS tree probabilities against exhaustive execution of the random generator."""
from collections import Counter
import itertools
from fractions import Fraction
import sys
import numpy as np
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from layout_weights import lib


def reference(adj,root):
    counts=Counter()
    def branch(stack,seen,edges,prob):
        while stack:
            p=stack[-1];choices=[v for v in adj[p] if v not in seen]
            if not choices:stack=stack[:-1];continue
            for q in choices:
                branch(stack+(q,),seen|{q},edges|{tuple(sorted((p,q)))},prob/len(choices))
            return
        counts[tuple(sorted(edges))]+=prob
    branch((root,),{root},frozenset(),Fraction(1));assert sum(counts.values())==1
    return counts


def main():
    report=[]
    for cols,rows in ((2,2),(3,2),(3,3),(4,3)):
        n=cols*rows;w=2*cols+1;h=2*rows+1;edges=[];adj=[[] for _ in range(n)]
        for v in range(n):
            for q in ([v+1] if v%cols<cols-1 else [])+([v+cols] if v//cols<rows-1 else []):
                edges.append((v,q));adj[v].append(q);adj[q].append(v)
        exact=[reference(adj,root) for root in range(n)]
        masks=set.union(*(set(r) for r in exact)) if n>9 else itertools.combinations(sorted(edges),n-1)
        checked=positive=0;totals=np.zeros(n);err=0.
        for mask in masks:
            flat=bytearray(b"#"*(w*h))
            def pos(v):return (2*(v//cols)+1)*w+2*(v%cols)+1
            for v in range(n):flat[pos(v)]=46
            for a,b in mask:flat[(pos(a)+pos(b))//2]=46
            logs=np.zeros(n);assert lib().dfs_logprob(bytes(flat),w,h,logs)==n
            expected=np.array([float(m.get(mask,0)) for m in exact]);estimated=np.exp(logs)
            assert np.allclose(expected,estimated,rtol=1e-12,atol=1e-15)
            totals+=estimated;checked+=n;positive+=int((expected>0).sum());err=max(err,float(abs(expected-estimated).max()))
        assert np.allclose(totals,1)
        report.append(dict(lattice=[cols,rows],root_and_tree_tests=checked,positive=positive,maximum_error=err))
    put(SURVEY/"dfs-probability-audit.json",encode(dict(reports=report,plan=digest(HERE/"density-worlds-plan.json"),
        kernel=digest(SURVEY/"layout_density.dll"))));print(report,flush=True)


if __name__=="__main__":main()
