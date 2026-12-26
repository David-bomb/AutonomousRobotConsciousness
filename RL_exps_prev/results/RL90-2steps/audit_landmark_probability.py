"""Independent generator-based check of the landmark placement likelihood and shuffled-first formula."""
from itertools import permutations
from math import comb
import importlib
import json
import sys
import numpy as np
from landmark_probability import kernel,likelihood
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest
sys.path.insert(0,str(ROOT))
gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")


def reach_by_subsets(probabilities,j,cap):
    # Coefficient k is the sum of all products of k failures excluding candidate j.
    coeff=np.array([1.])
    for a,p in enumerate(probabilities):
        if a!=j:coeff=np.convolve(coeff,[1.,1.-p])[:cap]
    n=len(probabilities)
    return sum(c/comb(n-1,k) for k,c in enumerate(coeff))/n


def reference(row):
    grid=row["grid"];edges=gen.graph(grid);w=len(grid[0]);h=len(grid)
    points={k:[p for p in edges if grid[p[1]][p[0]]==k] for k in "AFRB"}
    a,=points["A"];b,=points["B"];sites=points["F"]+points["R"]
    da=gen.lengths(edges,a);db=gen.lengths(edges,b);direct=da[b]
    firsts=[p for p,d in da.items() if 4<=d<=min(27,direct//2) and d+db[p]>=direct+2]
    distances={q:gen.lengths(edges,q) for q in firsts}
    result=np.zeros(16)
    for t,tier in enumerate(gen.TIERS):
        lo,hi=tier.half_size
        if not(lo<=w//2<=hi and lo<=h//2<=hi and tier.minimum_direct<=direct<=tier.minimum_direct+26):continue
        goals=sum(tier.minimum_direct<=d<=tier.minimum_direct+26 for d in da.values())
        xs=range(tier.first_margin[0],tier.first_margin[1]+1);ys=range(tier.second_margin[0],tier.second_margin[1]+1)
        ps=[];target=[]
        distractors={p for p in edges if p not in (a,b) and da[p]>=4 and da[p]+db[p]>direct}
        for first in firsts:
            leg=distances[first];p_emit=0.;p_match=0.
            for y in ys:
                seconds=[p for p,d in leg.items() if p not in (a,b,first) and 4<=d<=43 and
                         da[first]+d+y<min(direct,100) and db[p]+d<=99 and db[p]<=93 and da[p]+db[p]>=direct]
                if not seconds:continue
                for second in seconds:
                    others=distractors-{first,second}
                    if len(others)<2:continue
                    for x in xs:
                        small=da[first]+x;big=da[first]+leg[second]+y
                        if not(0<small<direct and 0<big<direct):continue
                        base=1/(len(xs)*len(ys)*len(seconds));p_emit+=base
                        if first not in sites or second not in sites:continue
                        k=grid[first[1]][first[0]];l=grid[second[1]][second[0]]
                        if k==l or not(set(sites)-{first,second})<=others:continue
                        f,hp=(small,big) if k=="F" else (big,small)
                        if (f,hp)!=(row["fuel"],row["health"]):continue
                        result[8+t]+=1;p_match+=base/(2*len(others)*(len(others)-1))
            ps.append(p_emit);target.append(p_match)
        for j,value in enumerate(target):
            if not value:continue
            result[t]+=value*reach_by_subsets(ps,j,16)/(len(edges)*goals)
            result[4+t]+=value/(len(firsts)*len(edges)*goals)
        result[12+t]=result[t]/(4*(hi-lo+1)**2)
    return result


def main():
    dll=kernel();cases=0;worst=0.;maximum=0.
    for probs in ([0.,1.],[.1,.4,.9],[.8,0.,1.,.5,.3],[.2,.7,.3,.7,.9,.5]):
        chance=np.array(probs);n=len(chance)
        for cap in range(1,n+1):
            exact=np.zeros(n);norders=0
            for order in permutations(range(n)):
                survival=1.
                for j in order[:cap]:exact[j]+=survival;survival*=1-probs[j]
                norders+=1
            for j in range(n):
                fast=dll.landmark_reached(chance,n,j,cap)
                worst=max(worst,abs(fast-exact[j]/norders),abs(fast-reach_by_subsets(probs,j,cap)));cases+=1
    assert worst<1e-12
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    checked=[]
    for i in (4000,4011,4026,4032,4038,4041,4052,4059):
        r=json.loads(raw[i]);flat="".join(r["grid"]);p=flat.index("A")
        fast=likelihood(flat.replace("A",".").encode(),len(r["grid"][0]),len(r["grid"]),p,r["fuel"],r["health"])
        slow=reference(r);assert np.array_equal(fast[8:12],slow[8:12]) and fast[12:].sum()>0
        delta=float(np.max(abs(fast-slow)/np.maximum(1.e-280,abs(slow))));maximum=max(maximum,delta)
        assert delta<1.e-9,(i,fast,slow)
        checked.append(dict(index=i,geometry=r["geometry"],tier=r["tier"],family=r["family"],relative_error=delta))
    result=dict(exhaustive_shuffles=cases,maximum_absolute_error=worst,maps=checked,maximum_relative_error=maximum,
                source=digest(ROOT/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py"),kernel=digest(SURVEY/"landmark_likelihood.dll"),
                assumption="One draw attempt conditional on fixed layout. The returned dimension-marginal score does not integrate the redraw distribution of layouts or the probability of failure in up to 21 preceding attempts.")
    put(SURVEY/"landmark-probability-audit.json",encode(result));print(cases,worst,maximum,flush=True)


if __name__=="__main__":main()
