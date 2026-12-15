"""Two exact finite enumerations and an aggregate test of the deployed DLL."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import itertools
import json
import math
from sampler import HERE,lattice,np,population

edges=[tuple(map(int,e)) for e in lattice(3,2)]
adj=[[(v if i==u else u,e) for e,(u,v) in enumerate(edges) if i in (u,v)] for i in range(6)]
panels=[("free",[],[]),("one",[(0,1)],[(1,4)]),("two",[(0,1),(1,4)],[(0,3)]),
        ("cycle",[(0,1),(1,4),(3,4),(0,3)],[]),("cut",[],[(0,1),(0,3)])]

def mask(es):return sum(1<<edges.index(e) for e in es)
def forest(bits):
    groups=[{u} for u in range(6)]
    for e,(u,v) in enumerate(edges):
        if bits>>e&1:
            a=next(s for s in groups if u in s);b=next(s for s in groups if v in s)
            if a==b:return False
            a.update(b);groups.remove(b)
    return True

def prior(p):
    # Enumerate forward, merging identical ordered states at each native event.
    layer={((i,),1<<i,0):Q(1,6) for i in range(6)}
    for _ in range(11):
        nxt=defaultdict(Q)
        for (active,seen,tree),w in layer.items():
            for i,u in enumerate(active):
                z=(1-p)/len(active)+(p if i+1==len(active) else 0)
                options=[(v,e) for v,e in adj[u] if not seen>>v&1]
                if not options:nxt[active[:i]+active[i+1:],seen,tree]+=w*z
                for v,e in options:nxt[active+(v,),seen|1<<v,tree|1<<e]+=w*z/len(options)
        layer=nxt
    result={tree:w for (active,seen,tree),w in layer.items() if not active and seen==63}
    assert sum(result.values())==1
    return result

def proposal(p,opened,closed):
    out=defaultdict(Q);wrong=defaultdict(Q);fake=None
    good={t:forest(t|opened) for t in range(128)}
    if not good[0]:return {},{},None
    # Carry proposal probabilities and target/proposal correction separately.
    layer={((i,),frozenset([i]),0):(Q(1,6),Q(1,6)) for i in range(6)}
    for _ in range(11):
        nxt=defaultdict(lambda:[Q(0),Q(0)])
        for (active,seen,t),(cw,qw) in layer.items():
            opt=[]
            for j,u in enumerate(active):
                nei=[(v,e) for v,e in adj[u] if v not in seen]
                base=(1-p)/len(active)+p*(j==len(active)-1)
                if not nei:opt.append(((active[:j]+active[j+1:],seen,t),base))
                added=0
                for v,e in nei:
                    new=t|1<<e
                    if closed>>e&1 or not good[new]:continue
                    opt.append(((active+(v,),seen|{v},new),base/len(nei)));added+=1
                if nei and not added and fake is None:
                    fake=dict(active=active,seen=sorted(seen),tree=t,blocked_vertex=u,geometric_neighbors=nei)
            z=sum(w for _,w in opt)
            for key,local in opt:
                q=local/z;nxt[key][0]+=cw*q*z;nxt[key][1]+=qw*q
        layer=nxt
    for (a,v,t),(cw,qw) in layer.items():
        assert not a and len(v)==6 and t&opened==opened
        out[t]+=cw;wrong[t]+=qw
    return dict(out),dict(wrong),fake

def physical(t):
    front=[(0,None)];seen={0}
    for u,first in front:
        if u==5:return first
        for v,e in adj[u]:
            if t>>e&1 and v not in seen:
                seen.add(v);front.append((v,v if first is None else first))
    raise AssertionError("disconnected")
def summarize(d):
    mass=sum(d.values())
    if not mass:return dict(mass="0")
    return dict(mass=str(mass),trees={str(t):str(v/mass) for t,v in d.items()},
                marginals=[str(sum(v for t,v in d.items() if t>>e&1)/mass) for e in range(len(edges))],
                first_east=str(sum(v for t,v in d.items() if physical(t)==1)/mass))
def test():
    out=HERE/"runs/CG00";out.mkdir(parents=True,exist_ok=False)
    results=[];peak=0.
    for p in (Q(0),Q(24,25)):
        prior_dist=prior(p)
        for name,op,cl in panels:
            opened,closed=mask(op),mask(cl)
            d={t:w for t,w in prior_dist.items() if t&opened==opened and not t&closed}
            weighted,wrong,fake=proposal(p,opened,closed);assert d==weighted
            ust={t:Q(1) for t in d}
            rec=dict(mode=str(p),panel=name,truth=summarize(d),proposal=summarize(weighted),
                     unweighted=summarize(wrong),conditional_ust=summarize(ust),false_removal=fake)
            if d:
                kinds=np.array([1 if opened>>e&1 else -1 if closed>>e&1 else 0 for e in range(7)],np.int32)
                for arm,law in (("G",d),("U",ust)):
                    est=defaultdict(float);mass=0.;raw=[]
                    for i in range(512):
                        seed=int(np.random.SeedSequence([7300,int(p*100),panels.index((name,op,cl)),i]).generate_state(1)[0])
                        ts,ws,diag=population(6,lattice(3,2),kinds,arm,seed,float(p))
                        z=(math.exp(diag["log_mass"]) if arm=="G" else 1.) if diag["alive"] else 0.
                        mass+=z/512
                        for tree,w in zip(ts,ws):
                            if w:est[int(np.dot(tree,1<<np.arange(7)))]+=w*z/512
                        raw.append(dict(seed=seed,**diag))
                    total=float(sum(law.values()));err=max(abs(est.get(t,0)/mass-float(law.get(t,0))/total) for t in set(est)|set(law))
                    mass_err=abs(mass-total) if arm=="G" else None
                    peak=max(peak,err,mass_err or 0)
                    rec[arm]=dict(estimated_mass=mass,max_distribution_error=err,mass_error=mass_err)
                    (out/f"{name}-{p.numerator}-{arm}.json").write_text(json.dumps(raw))
            results.append(rec)
    (out/"result.json").write_text(json.dumps(dict(edges=edges,results=results,maximum_error=peak),indent=2))
    assert peak<=.08
    print("CG00 verified",peak)
if __name__=="__main__":test()
