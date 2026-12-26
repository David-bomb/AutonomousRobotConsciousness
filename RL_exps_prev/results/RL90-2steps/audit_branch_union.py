"""Measure complementarity of unchanged-wave9 continuations after a single sampled deviation."""
from collections import Counter
import json
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def main():
    total=Counter();cases=[]
    for i in range(600):
        name=f"{i:05}.json"
        start=json.loads((SURVEY/"initial-branches"/name).read_bytes())
        early=json.loads((SURVEY/"early-physical-data"/name).read_bytes())
        late=json.loads((SURVEY/"late-opportunity-data"/name).read_bytes())
        assert start["geometry"]==early["geometry"]==late["geometry"]
        base=late["base"]["outcome"]
        assert start["runs"][str(start["original"])]==late["base"] and early["base"]==base
        if base=="SUCCESS":
            total["parent_success"]+=1
            continue
        stages={"first":[start["runs"]],
                "moving":[r["runs"] for r in early["forks"]],
                "late":[r["branches"] for r in late["forks"]]}
        wins=[k for k,groups in stages.items() if any(r["outcome"]=="SUCCESS" for g in groups for r in g.values())]
        total["parent_failures"]+=1
        total["rescued_by_single_sampled_move"]+=bool(wins)
        total["any_opening_or_moving"]+=bool(set(wins)&{"first","moving"})
        total["overlap_opening_and_moving"]+=("first" in wins and "moving" in wins)
        for stage in wins:total[stage]+=1
        cases.append(dict(geometry=late["geometry"],supported=sorted(wins)))
    refs={n:digest(SURVEY/n) for n in ("initial-branch-audit.json","early-physical-audit.json","late-physical-audit.json")}
    put(SURVEY/"single-change-union.json",encode(dict(geometries=600,counts=total,refs=refs,cases=cases)))
    print(total,flush=True)


if __name__=="__main__":main()
