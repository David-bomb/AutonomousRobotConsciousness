"""Measure the agent-call versus physical-step discounted objective on genuine paired endings."""
from collections import Counter
from functools import lru_cache
import json
import numpy as np
from pack_selection_runs import archive
from prepare_wave3 import HERE,SURVEY,digest,encode,put

GAMMA=.995
PENALTY=-.001


@lru_cache(None)
def discounted(win,length):
    assert length>=1
    terminal=1. if win else -1.
    factor=GAMMA**(length-1)
    formula=PENALTY*(1.-factor)/(1.-GAMMA)+factor*terminal
    recursive=terminal
    for _ in range(length-1):recursive=PENALTY+GAMMA*recursive
    assert abs(formula-recursive)<1e-12
    return formula


def ending(cases,p,t):
    while p not in cases:p+="0"
    c=cases[p];ordinary=int(c["ordinary"]=="SUCCESS");tail=c["tail"]
    guide=int(tail["outcome"]=="SUCCESS") if tail else ordinary
    physical=c["steps"]-t;guided=(tail["steps"] if tail else c["steps"])-t
    compressed=(c["prefix"] if tail else c["steps"])-t
    assert min(physical,guided,compressed)>0
    return dict(ordinary=ordinary,guide=guide,ordinary_n=physical,guide_n=guided,calls=compressed,
                ordinary_discount=discounted(ordinary,physical),guide_discount=discounted(guide,guided),
                call_discount=discounted(guide,compressed))


def main():
    scores={};small=set();files=[];stats=Counter();equal=Counter()
    out=SURVEY/"discount-clock-data";out.mkdir(exist_ok=True)
    for i in range(1600):
        name=f"{i:05}.json";t=json.loads((SURVEY/"sequential-return-data"/name).read_bytes())
        c=json.loads((SURVEY/"terminal-credit-data"/name).read_bytes());nodes={}
        for k,n in t["nodes"].items():
            a,b=[ending(c["cases"],k+bit,n["t"]) for bit in "01"];nodes[k]=[a,b]
            real=b["ordinary"]-a["ordinary"];old=b["guide"]-a["guide"]
            delta=b["ordinary_discount"]-a["ordinary_discount"]
            stats["nodes"]+=1
            if real:
                stats["real_differences"]+=1;scores.setdefault("ordinary",[]).append(abs(delta))
                assert delta*real>=-1e-13
                if abs(delta)<.05:small.add(i);stats["ordinary_below_05"]+=1
                stats["ordinary_below_01"]+=abs(delta)<.01
            if old:
                for key in ("guide_discount","call_discount"):
                    scores.setdefault(key,[]).append(abs(b[key]-a[key]));assert (b[key]-a[key])*old>=-1e-13
            if not real:
                label="success" if a["ordinary"] else "failure"
                equal[label+"_ties"]+=1
                dt=b["ordinary_n"]-a["ordinary_n"]
                if dt:
                    equal[label+"_different_durations"]+=1
                    # Above floating-point saturation the mathematical preference still exists.
                    if abs(delta)>1e-13:
                        assert (dt*delta>0)==(not a["ordinary"])
                        equal[label+"_measurably_ordered"]+=1
            d1=b["guide_discount"]-a["guide_discount"];d2=b["call_discount"]-a["call_discount"]
            if not old:
                stats["guide_ties_clock_reversed"]+=((d1>1e-12 and d2< -1e-12) or (d1< -1e-12 and d2>1e-12))
                stats["guide_ties_clock_erased"]+=abs(d1)>1e-12 and abs(d2)<=1e-12
        dest=out/name;put(dest,encode(dict(geometry=c["geometry"],index=i,nodes=nodes)));files.append(dest)
    archive("discount-clock",files)
    summary={n:dict(n=len(v),minimum=min(v),median=float(np.median(v)),mean=float(np.mean(v))) for n,v in scores.items()}
    record=dict(maps=1600,stats=stats,ties=equal,absolute_preference=summary,small_geometry_count=len(small),fit=len(small)>=10,
                checked_durations=discounted.cache_info().currsize,archive=digest(HERE/"discount-clock.zip"),plan=digest(HERE/"discount-clock-plan.json"))
    put(SURVEY/"discount-clock.json",encode(record));print(record,flush=True)

if __name__=="__main__":main()
