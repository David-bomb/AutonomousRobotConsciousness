"""Separate pre-contact, one-service, and post-second-service outcomes in raw paired trips."""
import argparse
from collections import Counter,defaultdict
import json
import statistics
from shared import HERE,MOVES,make_env,rows

def report(bank,file,names):
    data=[json.loads(l) for l in (HERE/file).read_bytes().splitlines()]
    maps={r["geometry"]:r for r in rows(bank)[0]}
    result={}
    for name in names:
        groups=defaultdict(Counter);steps=defaultdict(list);energy=defaultdict(list)
        for row in data:
            t=row["reference"] if name=="wave4" else row["results"][name]
            ref=row["reference"];s=t["first"];kind=s["kind"] if s else "none"
            c=groups[kind];c["maps"]+=1;c["success"]+=t["status"]=="SUCCESS"
            c["changes_before_first"]+=t["before"]
            c["changed_maps"]+=bool(t["changes"])
            c["rescued"]+=t["status"]=="SUCCESS" and ref["status"]!="SUCCESS"
            c["lost"]+=t["status"]!="SUCCESS" and ref["status"]=="SUCCESS"
            if not s:
                c[t["status"]]+=1;continue
            bound=t["second"] if t["second"] is not None else t["steps"]
            c["changes_between"]+=sum(s["step"]<=a[0]<bound for a in t["changes"])
            c["changes_after_both"]+=sum(a[0]>=bound for a in t["changes"])
            c["one_service_action_steps"]+=bound-s["step"]
            if t["second"] is None:c["one_only_"+t["status"]]+=1
            else:c["reached_second"]+=1;c["after_both_"+t["status"]]+=1;steps[kind].append(bound-s["step"])
            env=make_env(maps[row["geometry"]])
            same=other=0
            for a in t["actions"][:bound]:
                old=env.refuels if kind=="F" else env.repairs
                env.step(MOVES[int(a)])
                current=env.refuels if kind=="F" else env.repairs
                if current>old and old:
                    if tuple(env.position)==tuple(s["position"]):same+=1
                    else:other+=1
            revisits=(env.refuels if kind=="F" else env.repairs)-1
            c["repeat_stops_before_second"]+=revisits;c["maps_with_repeat_stop"]+=revisits>0
            c["returns_to_first_site"]+=same;c["repetitions_at_another_site"]+=other
            if t["second"] is None and t["status"]=="SUCCESS":
                c["direct_after_repeat" if revisits else "direct_without_repeat"]+=1
            if t["second"] is not None and revisits:c["second_after_repeat"]+=1
            if t["second"] is not None:energy[kind].append(env.health if kind=="R" else env.fuel)
        result[name]={k:dict(c,median_moves_to_second=statistics.median(steps[k]) if steps[k] else None,
                              median_remaining_first_resource=statistics.median(energy[k]) if energy[k] else None) for k,c in groups.items()}
    dst=(HERE/file).with_suffix(".phase.json");dst.write_text(json.dumps(result,indent=2))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("file");p.add_argument("names",nargs="+");a=p.parse_args()
    report(a.bank,a.file,a.names)
