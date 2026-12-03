"""Fully enumerate each frozen author-side small observation against the independent reference solver."""
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from check_worlds import exact_worlds

HERE=Path(__file__).resolve().parent
BR=HERE.parent
def passes(mode,observed,actual):
    m=mode.lower()
    assert m in ("both","f","r","none","neither","off","blind","no")
    return ((m not in ("both","f") or observed[0]==actual[0]) and
            (m not in ("both","r") or observed[1]==actual[1]))
def audit(tag):
    root=BR/"runs"/tag
    file=root/"exhaustive.json"
    rr=json.loads(file.read_bytes())
    totals=Counter()
    for r in rr:
        v=r["obs"];p=tuple(v["position"]);target=tuple(r["address"])
        expected=(v["fuel_distance"],v["repair_distance"])
        exact=r["exact"]
        samples=list(exact_worlds(v,target))
        assert len(samples)==exact["nodes"]
        for mode,summary in exact["modes"].items():
            accepted=[(board,answer) for board,(readings,answer) in samples if passes(mode,expected,readings)]
            masks=sorted({mask for _,(_,mask) in accepted if mask})
            assert summary["accepted"]==len(accepted) and summary["distinct_sets"]==masks,(r["case"],target,mode)
            strong=any((a&b)==0 for a,b in combinations(masks,2))
            assert (summary["kind"]=="strong")==strong,(r["case"],target,mode)
            totals["mode_checks"]+=1
        totals["addresses"]+=1
        totals["board_address_checks"]+=len(samples)
        totals["zero_length"]+=sum(d==0 for _,(_,(d,_)) in samples)
        totals["unreachable"]+=sum(d is None for _,(_,(d,_)) in samples)
    result=dict(tag=tag,checks=dict(totals),artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    with (HERE/(tag+"-audit.json")).open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    audit(sys.argv[1])
