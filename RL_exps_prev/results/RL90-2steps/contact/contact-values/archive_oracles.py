"""How much can true first-contact measurements explain in complete existing W9 sibling returns?"""
from collections import Counter,defaultdict
from itertools import combinations
import json
from contact_banks import HERE,put
from fit_contact import targets
def preferred(ranks,old):
    top=max(ranks.values())
    if ranks[old]==top:return old
    return min(k for k,v in ranks.items() if v==top)
def main():
    matrix=Counter();out={};cases=[];maps=defaultdict(set);mechanisms={};residual=[];same=Counter();twin_cases=[]
    for path in sorted((HERE/"branches").glob("archived-*.json")):
        for c in json.loads(path.read_bytes())["maps"]:
            for s in c["states"]:
                old=s["selected"];runs={int(k):v for k,v in s["actions"].items()};typ=s["original_first"];g=int(typ=="R")
                for r in runs.values():
                    win=r["full_outcome"]=="SUCCESS";matrix[f"{r['kind']} / viable={r['viable']} / success={win}"]+=1
                    assert not win or r["viable"],(c["name"],r)
                ranks={
                    "nearest-true-gradient":{a:-r["nearest_gradient"][g] for a,r in runs.items()},
                    "first-contact-type":{a:2*(r["kind"]==typ)+int(r["site"]>=0) for a,r in runs.items()},
                    "earliest-real-contact":{a:(int(r["site"]>=0 or r["kind"]=="SUCCESS"),-r["length"]) for a,r in runs.items()},
                    "real-viability":{a:int(r["viable"]) for a,r in runs.items()},
                    "real-contact-value":{a:targets(r)[12] for a,r in runs.items()},
                    "true-terminal":{a:int(r["full_outcome"]=="SUCCESS") for a,r in runs.items()}}
                base=runs[old]["full_outcome"]=="SUCCESS"
                mixed_identical=False
                for ra,rb in combinations(runs.values(),2):
                    if ra["site"]<0 or rb["site"]<0:continue
                    if (ra["site"],ra["length"],ra["fuel"],ra["health"])!=(rb["site"],rb["length"],rb["fuel"],rb["health"]):continue
                    same["pairs_with_identical_contact_site_time_and_stocks"]+=1
                    if (ra["full_outcome"]=="SUCCESS")!=(rb["full_outcome"]=="SUCCESS"):
                        mixed_identical=True;same["opposite_terminal_success"]+=1
                        if len(twin_cases)<25:twin_cases.append(dict(name=c["name"],geometry=c["geometry"],step=s["step"],first=ra,second=rb))
                same["forks_with_identical_contact_opposite_success"]+=mixed_identical
                for k,rank in ranks.items():
                    a=preferred(rank,old);r=runs[a];win=r["full_outcome"]=="SUCCESS"
                    spec=out.setdefault(k,Counter());spec["forks"]+=1;spec["baseline_wins"]+=int(base);spec["chosen_wins"]+=int(win)
                    spec["switched"]+=int(a!=old);spec["gains"]+=int(win and not base);spec["losses"]+=int(base and not win)
                    if win and not base:maps[k+"-gained"].add(c["geometry"])
                    if base and not win:maps[k+"-lost"].add(c["geometry"])
                    if k=="real-contact-value" and base!=win and len(cases)<60:
                        cases.append(dict(name=c["name"],geometry=c["geometry"],step=s["step"],original_first=typ,
                                          W9=runs[old],chosen=r,delta_wins=int(win)-int(base)))
                    before=runs[old]
                    if before["kind"]!=r["kind"]:how=before["kind"]+" -> "+r["kind"]
                    elif before["site"]<0:how="same no-contact terminal"
                    elif before["site"]!=r["site"]:how="same type, changed site"
                    elif before["length"]!=r["length"]:how="same site, earlier" if r["length"]<before["length"] else "same site, later"
                    else:how="identical site, time and reserve"
                    tag="gain" if win and not base else "loss" if base and not win else "both_success" if win else "both_failure"
                    mechanisms.setdefault(k,{}).setdefault(how,Counter())[tag]+=1
                    terminal=preferred(ranks["true-terminal"],old)
                    if k=="real-contact-value" and not win and runs[terminal]["full_outcome"]=="SUCCESS":
                        residual.append(dict(name=c["name"],geometry=c["geometry"],step=s["step"],real_contact_choice=r,
                                             successful_alternative=runs[terminal]))
    put(HERE/"archived-endpoint-comparison.json",dict(matrix=matrix,strategies=out,distinct_maps={k:len(v) for k,v in maps.items()},
          counterexamples=cases,scope="One counterfactual action at an archived training fork followed by the unchanged wave9. Counts over forks are not a new map bank."))
    put(HERE/"archived-contact-mechanisms.json",dict(by_strategy=mechanisms,identical_contacts=same,
          opposite_cases=twin_cases,successful_alternative_missed_by_true_contact_value=residual))
    print(out,flush=True)
if __name__=="__main__":main()
