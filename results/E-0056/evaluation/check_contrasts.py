"""Recompute the primary two conditional T01 contrasts and paired full E18-dev comparisons."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/"runs"
def read(name):return json.loads((RUN/name).read_bytes())
def rows(name):return [json.loads(v) for v in (RUN/name).read_bytes().splitlines()]

def main():
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows("DS02d-observations.jsonl"):
        n=r["name"]
        if not r["raw_joint"]:
            grouped["recovered"][n].append(r["joint"]>0)
        for k in (1,2):
            if r["lower"][k-1]<0 or r["lengths"][k]<=r["lower"][k-1]:
                continue
            for mode in ("joint","masked"):
                a=r["modes"][mode]["move"][k]
                grouped[mode][n].append(a>=0 and bool(r["truth"][k] & (1<<a)))
    measured={}
    diagnostic=read("DS02d-summary.json")["sections"]["all"]
    for key,by_map in grouped.items():
        stat=dict(maps=len(by_map),n=sum(map(len,by_map.values())),mean=mean(map(mean,by_map.values())))
        reference=diagnostic["recovery_given_no_raw" if key=="recovered" else key+"_excess_FR_hit"]
        assert stat["maps"]==reference["maps"] and stat["n"]==reference["n"] and abs(stat["mean"]-reference["mean"])<1e-10
        measured[key]=stat
    pair={}
    model=read("DS03-selected.json")["tag"]
    rr={r["name"]:r for r in rows(model+"-dev.jsonl")}
    for tag in ("DS00",read("DS02s-r1-selected.json")["tag"],"DS04-masked","DS04-separate","DS04-raw"):
        alt={r["name"]:r for r in rows(tag+"-dev.jsonl")}
        assert len(alt)==100 and set(alt)==set(rr) and all(r["steps"]==len(r["moves"]) for r in alt.values())
        pair[tag]=dict(score=sum(r["success"] for r in alt.values()),
            gained=sum(r["success"]>alt[n]["success"] for n,r in rr.items()),
            lost=sum(r["success"]<alt[n]["success"] for n,r in rr.items()),
            identical=sum(r["moves"]==alt[n]["moves"] for n,r in rr.items()))
    out=dict(diagnostic=measured,model=model,score=sum(r["success"] for r in rr.values()),comparisons=pair)
    with (HERE/"contrast-audit.json").open("x",encoding="utf-8") as file:
        json.dump(out,file,indent=2)
        file.write("\n")
    print(json.dumps(out))

if __name__=="__main__":
    main()
