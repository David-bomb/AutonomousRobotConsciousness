"""Pair all rankings on exactly the same first observation and actual first-action label."""
from collections import Counter
import itertools,sys
import numpy as np
from common import HERE,rows,write,read
from controller import selected
from measure import bundles
from physical import ride,check
from ledger import Ledger
METHODS=("w9","grammar","grammar_matched","window","full")
def alternatives(e,z,threshold):
    own=e["own"];mask=np.asarray(z["possible"]);p=np.array(z["grammar"])
    gram=int(np.where(mask,p,-100).argmax()) if mask.any() else own
    matched=gram if z["methods"]["full"]["stats"][2]>=12 and p[gram]-p[own]>threshold else own
    return dict(w9=own,grammar=gram,grammar_matched=matched,window=selected(z,own,"window",threshold),full=selected(z,own,"full",threshold))
def table(items,key):
    metrics={};pairs={}
    for m in METHODS:
        vals=[x[key][m] for x in items];metrics[m]=sum(vals)
    for a,b in itertools.permutations(METHODS,2):
        d=[int(x[key][a])-int(x[key][b]) for x in items];pairs[a+"|"+b]=dict(gains=d.count(1),losses=d.count(-1),net=sum(d))
    return dict(maps=len(items),totals=metrics,pairs=pairs)
def main():
    threshold=read(HERE/"choice.json")["threshold"];stages=[f"bank-{i}" for i in range(106,110)]
    allrows={r["geometry"]:r for s in stages for r in rows(s)}
    bs=bundles(stages);rules=("union","first_full_vs_w9","first_window_vs_grammar","first_window_vs_matched")
    lists={r:[] for r in rules}
    for geo,name,events in bs:
        seen=set()
        for e,z in events:
            a=alternatives(e,z,threshold)
            conditions=(len(set(a.values()))>1,a["full"]!=a["w9"],a["window"]!=a["grammar"],a["window"]!=a["grammar_matched"])
            for rule,flag in zip(rules,conditions):
                if not flag or rule in seen:continue
                seen.add(rule);lists[rule].append(dict(geometry=geo,name=name,step=e["step"],old=e["old"],prefix=e["prefix"],slack=e["slack"],
                    actions=a,correct={k:v in e["decreasing"] for k,v in a.items()}))
    report={k:table(v,"correct") for k,v in lists.items()};write(HERE/"common-directions.json",dict(cohorts=report,rows=lists))
    if len(sys.argv)>1 and sys.argv[1]=="directions":print("paired directions",report["first_window_vs_grammar"]["pairs"]["window|grammar"],flush=True);return
    # Same 24 geometry hashes and intervention points as the preregistered physical comparisons.
    subset=sorted(lists["first_full_vs_w9"],key=lambda e:e["geometry"])[:24];trips=[];extra=0
    for r in subset:
        p=HERE/"paired-trips"/(r["name"]+".json");prior=read(p);a=r["actions"];base=a["w9"];full=a["full"];row=allrows[r["geometry"]]
        assert prior["event"]["step"]==r["step"] and prior["event"]["alternative"]==full
        variants={base:prior["baseline"],full:prior["treatment"]};led=Ledger(row)
        for b in sorted(set(a.values())-variants.keys()):
            extra+=1;dst=HERE/"paired-supplement"/(r["name"]+f"-{b}.json")
            if not dst.exists():write(dst,ride(row,dict(r,own=base,alternative=b)))
            variants[b]=read(dst);check(led,variants[b])
        for v in variants.values():check(led,v)
        trips.append(dict(**r,finish={k:variants[b]["outcome"]=="SUCCESS" for k,b in a.items()},
            first={k:variants[b]["first"] is not None for k,b in a.items()},routes={str(b):[v["outcome"],v["steps"],v["first"]] for b,v in variants.items()}))
    write(HERE/"common-finishes.json",dict(extra_trajectories=extra,table=table(trips,"finish"),first_service=table(trips,"first"),rows=trips))
    print("same physical 24",table(trips,"finish")["totals"],extra,flush=True)
if __name__=="__main__":main()
