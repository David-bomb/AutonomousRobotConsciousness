"""Direct recorded changes of terminal return, including reversals under strictly higher resources."""
from collections import Counter,defaultdict
from itertools import combinations
from argparse import ArgumentParser
import json
from banks import HERE,write

def ok(t):return t["outcome"]=="SUCCESS"
def first_difference(s,t):
    return next((i for i,(a,b) in enumerate(zip(s,t)) if a!=b),min(len(s),len(t)))

def quantify(records):
    counter=Counter();axes=defaultdict(Counter);geom=defaultdict(set);examples=defaultdict(list)
    by_delta=defaultdict(Counter);availability=Counter()
    for r in records:
        counter["maps"]+=1;availability[str(len(r["legal"]))]+=1
        g=r["geometry"];banks=r["budgets"]
        if not banks:continue
        counter["eligible"]+=1;native=banks[0]
        assert native["delta"]==[0,0]
        for b in banks:
            trips=b["trips"]
            counter["observed_stocks"]+=1;counter["trips"]+=len(trips)
            counter["steps"]+=sum(z["steps"] for z in trips.values())
            counter["success"]+=sum(ok(z) for z in trips.values())
            key=",".join(map(str,b["delta"]));stats=by_delta[key]
            stats["maps"]+=1;stats["changed_wave9_action"]+=int(b["base"]!=native["base"])
            cand=[a for a,t in trips.items() if ok(t)]
            stats["any_success"]+=bool(cand)
            stats["mixed_fates"]+=int(bool(cand) and len(cand)<len(trips))
            stats["wave9_success"]+=ok(trips[str(b["base"])])
            if b is native:
                if stats and bool(cand) and len(cand)<len(trips):geom["native_discriminates"].add(g)
                if cand and not ok(trips[str(b["base"])]):geom["native_rescuable"].add(g)
            else:
                native_winners={a for a,t in native["trips"].items() if ok(t)}
                stats["success_set_changes"]+=set(cand)!=native_winners
                stats["fixed_actions"]+=len(trips)
                stats["changed_fixed_action_outcome"]+=sum(ok(t)!=ok(native["trips"][a]) for a,t in trips.items())
                for a,c in combinations(trips,2):
                    at=int(ok(trips[a]))-int(ok(trips[c]))
                    before=int(ok(native["trips"][a]))-int(ok(native["trips"][c]))
                    stats["compared_pairs"]+=1
                    if before and at==-before:
                        stats["strict_reversals"]+=1;geom["strict_reversals"].add(g)
                        examples["strict_reversals"].append(dict(name=r["name"],geometry=g,delta=b["delta"],actions=[a,c],native=before,near=at))
                    if before==0 and at:
                        stats["native_tie_split"]+=1;geom["native_tie_split"].add(g)
                    if before and not at:stats["native_contrast_tied"]+=1
        for axis,j in (("fuel",0),("health",1)):
            ordered=sorted((b for b in banks if b["delta"][1-j]==0),key=lambda b:b["delta"][j])
            c=axes[axis]
            for a in ordered[0]["trips"]:
                hits=[int(ok(b["trips"][a])) for b in ordered]
                errors=min(sum(hits[:k])+len(hits[k:])-sum(hits[k:]) for k in range(len(hits)+1))
                first_success=next((k for k,h in enumerate(hits) if h),len(hits))
                c["monotone_values"]+=len(hits)
                c["best_monotone_threshold_errors"]+=errors
                c["false_success_above_first_success"]+=hits[first_success:].count(0)
                if errors:
                    geom["monotone_incompatible_"+axis].add(g)
                    examples["nonmonotone_sequence_"+axis].append(dict(name=r["name"],geometry=g,first_action=int(a),
                        values=[b["stock"][j] for b in ordered],other=ordered[0]["stock"][1-j],
                        finishes=hits,minimum_threshold_errors=errors))
            for low,high in zip(ordered,ordered[1:]):
                c=axes[axis];c["stock_pairs"]+=1
                lo,hi=low["trips"],high["trips"]
                lb,hb=lo[str(low["base"])],hi[str(high["base"])]
                c["unforced_improves"]+=int(not ok(lb) and ok(hb))
                c["unforced_worsens"]+=int(ok(lb) and not ok(hb))
                lower_best={a for a,t in lo.items() if ok(t)}
                higher_best={a for a,t in hi.items() if ok(t)}
                c["changed_success_set"]+=lower_best!=higher_best
                if lower_best!=higher_best:geom["changed_success_set_"+axis].add(g)
                for a,b in combinations(lo,2):
                    lower=int(ok(lo[a]))-int(ok(lo[b]))
                    higher=int(ok(hi[a]))-int(ok(hi[b]))
                    c["action_rank_pairs"]+=1
                    c["ties_split"]+=lower==0 and higher!=0
                    c["contrasts_merge"]+=lower!=0 and higher==0
                    if lower*higher<0:
                        c["strict_order_reversals"]+=1;geom["strict_order_reversals_"+axis].add(g)
                        examples["adjacent_reversal_"+axis].append(dict(name=r["name"],geometry=g,actions=[int(a),int(b)],
                            low=low["stock"],high=high["stock"],low_advantage=lower,high_advantage=higher))
                for a in lo:
                    u,v=lo[a],hi[a]
                    c["fixed_action_pairs"]+=1
                    if ok(u) and not ok(v):
                        c["higher_loses"]+=1;geom["higher_loses_"+axis].add(g)
                        examples["higher_loses_"+axis].append(dict(name=r["name"],geometry=g,action=int(a),
                            low=low["stock"],high=high["stock"],low_outcome=u["outcome"],high_outcome=v["outcome"],
                            divergence=first_difference(u["actions"],v["actions"]),low_steps=u["steps"],high_steps=v["steps"]))
                    if not ok(u) and ok(v):c["higher_wins"]+=1
    return dict(counts=counter,legal_degrees=availability,axes=axes,by_delta=by_delta,
                unique_maps={k:len(v) for k,v in geom.items()},examples=examples)

def main():
    p=ArgumentParser();p.add_argument("--out",default="response-surface.json")
    p.add_argument("--through",type=int,help="Summarize exactly the first N scheduled geometries after they finish.")
    arg=p.parse_args()
    records=[json.loads(f.read_bytes()) for f in sorted((HERE/"fit").glob("*.json"))]
    if arg.through is not None:
        records=[r for r in records if r["index"]<arg.through]
        assert len(records)==arg.through and {r["index"] for r in records}==set(range(arg.through))
    result=quantify(records)
    write(HERE/arg.out,result)
    print(result["counts"],result["axes"],result["unique_maps"],flush=True)
if __name__=="__main__":main()
