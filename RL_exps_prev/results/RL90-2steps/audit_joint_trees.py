"""Independently enumerate complete small mazes and both true distance fields for all tied sites."""
from collections import Counter
from functools import lru_cache
import random
import sys
import numpy as np
from prepare_wave3 import HERE,SURVEY,digest,encode,put
from audit_uniform_paths import all_trees, field
sys.path.insert(0,str(SURVEY))
from joint_tree_gauges import query,Unsupported


def audit():
    rng=random.Random(291148291);out=[]
    for nx,ny in ((3,2),(3,3),(4,3)):
        w,h,nodes,doors,mazes=all_trees(nx,ny)
        worst=0.;counts=Counter()
        @lru_cache(35000)
        def distances(i,sites):
            return field(mazes[i],sites,w)
        for j in range(150):
            original=rng.randrange(len(mazes));roads=mazes[original];sites=rng.sample(nodes,5)
            p=rng.choice(sorted(roads-set(sites)));prev=p
            if j%3:
                prev=rng.choice([p+d for d in (-w,1,w,-1) if p+d in roads])
            known={p:True,prev:True,**dict.fromkeys(sites,True)}
            for t in rng.sample(doors,rng.randrange(1,len(doors)//2+1)):
                known[t]=t in roads
            raw=bytearray(b"?"*(w*h))
            for t,v in known.items():raw[t]=46 if v else 35
            for t,label in zip(sites,b"FFRRB"):raw[t]=label
            groups=[tuple(sorted(sites[:2])),tuple(sorted(sites[2:4]))]
            ds=[distances(original,s) for s in groups]
            now=tuple(d[p] for d in ds);old=tuple(d[prev] if prev!=p else None for d in ds)
            try:mass,moves,one,first,paths=query(raw,w,h,sites[-1],p,prev,now,old)
            except Unsupported:counts["work_limit"]+=1;continue
            assert mass>0
            n=n_joint=n_fuel=0;gold=np.zeros((3,8));gold_f=np.zeros(8)
            for i,road in enumerate(mazes):
                if any((k in road)!=val for k,val in known.items()):continue
                n+=1;f=distances(i,groups[0])
                if f[p]!=now[0] or (old[0] is not None and f[prev]!=old[0]):continue
                fb=np.array([f.get(p+d,10000)==f[p]-1 for d in (-w,1,w,-1)])
                n_fuel+=1;gold_f[:4]+=fb
                r=distances(i,groups[1])
                if r[p]!=now[1] or (old[1] is not None and r[prev]!=old[1]):continue
                rb=np.array([r.get(p+d,10000)==r[p]-1 for d in (-w,1,w,-1)])
                n_joint+=1;gold[:,:4]+=[fb,rb,fb&rb]
            err=max(abs(mass-n_joint/n),abs(one-n_fuel/n),abs(moves-gold/n).max(),abs(first-gold_f/n).max())
            assert err<1e-9,(nx,ny,p,sites,err)
            worst=max(worst,err);counts["compared"]+=1;counts["previous_readings"]+=int(prev!=p)
            counts["real_tied_descent"]+=int(any(sum(d.get(p+k,10000)==d[p]-1 for k in (-w,1,w,-1))>1 for d in ds))
            counts["repair_changed_F_probability"]+=int(abs(moves[0]/mass-first/one).max()>1e-8)
        out.append(dict(lattice=[nx,ny],trees=len(mazes),counts=counts,max_absolute_error=worst))
    assert sum(z["counts"]["real_tied_descent"] for z in out)>0
    put(SURVEY/"joint-tree-gauges-audit.json",encode(dict(results=out,plan=digest(HERE/"joint-tree-gauges-plan.json"),
                                                         source=digest(SURVEY/"joint_tree_gauges.py"))))
    print(out,flush=True)


if __name__=="__main__":audit()
