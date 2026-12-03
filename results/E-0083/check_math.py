"""Exact order counting plus conditional opening/angle probabilities, independent of C++."""
from collections import Counter
import itertools,json
from pathlib import Path
import traceback
import numpy as np
from bridge_model import dll

HERE=Path(__file__).resolve().parent

def counts(n,edges):
    trees=Counter()
    for order in itertools.permutations(range(len(edges))):
        group=[{v} for v in range(n)];mask=0
        for e in order:
            a,b=edges[e];ia=next(k for k in group if a in k);ib=next(k for k in group if b in k)
            if ia is ib:continue
            ia.update(ib);group.remove(ib);mask|=1<<e
        trees[mask]+=1
    return trees

def exact(trees,edges,q,allow):
    m=len(edges);sz=1<<m
    out=np.zeros(2*sz+3*m+1);total=sum(trees.values())
    for tree,num in trees.items():
        choices=[]
        for i,k in enumerate(allow):
            p=1 if tree&(1<<i) else q
            choices.append([(a,pr) for a,pr in enumerate([1-p,p/2,p/2]) if k&(1<<a) and pr])
        for state in itertools.product(*choices):
            w=num/total*np.prod([pr for a,pr in state])
            mask=sum(1<<i for i,(a,_) in enumerate(state) if a)
            out[tree]+=w;out[sz+mask]+=w;out[-1]+=w
            for i,(a,_) in enumerate(state):out[2*sz+3*i+a]+=w
    return out

def main():
    out=HERE/"runs/RB00"
    try:
        cases=[];ladder=None
        for n,edges in ((4,[(0,1),(1,2),(2,3),(3,0),(0,2)]),
                      (6,[(0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5)])):
            trees=counts(n,edges);m=len(edges);sz=1<<m
            assert len(set(trees.values()))>1
            if n==6:
                kr=sum(c for t,c in trees.items() if t&(1<<5))/sum(trees.values())
                ust=sum(bool(t&(1<<5)) for t in trees)/len(trees)
                assert abs(kr-9/14)<1e-12 and ust==.6;ladder=dict(kr=kr,ust=ust)
            for q in (.15,.30):
                for allowed in ([7]*m,[2,1]+[7]*(m-2),[1]*m):
                    true=exact(trees,edges,q,allowed)
                    observed=np.zeros_like(true)
                    dll.bridge_toy(n,m,np.array(edges,np.int32).ravel(),np.array(allowed,np.int32),q,100000,observed)
                    observed/=100000
                    err=float(np.abs(true-observed).max())
                    conditional=float(np.abs(true/max(true[-1],1e-99)-observed/max(observed[-1],1e-99)).max())
                    assert err<=.02 and conditional<=.02,(n,q,allowed,err,conditional)
                    if allowed==[7]*m:
                        assert abs(true[-1]-1)<1e-9
                        if n==6:
                            marg=true[2*sz+3*5+1:2*sz+3*5+3].sum()
                            assert abs(marg-(39/56 if q==.15 else .75))<1e-9
                            ladder[str(q)]=marg
                    cases.append(dict(n=n,q=q,allow=allowed,normalizer=true[-1],max_error=err,conditional_error=conditional))
        f=np.zeros(7,np.int32);dll.bridge_fixture(f)
        assert f[0]==4 and f[1]==0 and f[2]>0 and f[3]>0 and f[4:].tolist()==[2,1,1],f
        r=dict(cases=cases,ladder=ladder,fixture=f.tolist(),draws=len(cases)*100000)
        (out/"summary.json").write_text(json.dumps(r,indent=2),encoding="utf-8");print(r["ladder"],f,r["draws"],flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
