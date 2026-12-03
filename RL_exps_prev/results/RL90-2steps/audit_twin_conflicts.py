"""Test all sampled inconsistent action sets against the full eight-action physics."""
from collections import Counter
import itertools
import json
from audit_twins import ROOT,HERE,SURVEY,verify_example,put,encode,digest


def main():
    sources=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    counts=Counter();cases=[];geometries=set()
    for i in range(2400):
        report=json.loads((SURVEY/"twin-observations"/f"{i:05}.json").read_bytes())
        for frame in report["frames"]:
            versions=[v for v in [frame["base"],*frame["variants"]] if v["safe"]]
            pairs=[(a,b) for a,b in itertools.combinations(versions,2) if not a["safe"]&b["safe"]]
            if not pairs:continue
            # Try ordinary proposals first. Stop as soon as an eight-action conflict has been witnessed.
            pairs.sort(key=lambda pair:sum(bool(v.get("enriched")) for v in pair))
            record=dict(index=i,geometry=report["geometry"],t=frame["t"],checked=0,ordinary=False,strict=False)
            for left,right in pairs:
                example=verify_example(json.loads(sources[i]),frame,left,right)
                record["checked"]+=1
                masks=[v["safe_including_collisions"] for v in example["worlds"]]
                record["example"]=example
                if not masks[0]&masks[1]:
                    record["strict"]=True
                    record["ordinary"]=not left.get("enriched") and not right.get("enriched")
                    geometries.add(report["geometry"])
                    break
            cases.append(record);counts["frames"]+=1
            counts["checked_pairs"]+=record["checked"]
            counts["strict"]+=int(record["strict"])
            counts["strict_ordinary"]+=int(record["ordinary"])
            counts["strict_at_start"]+=int(record["strict"] and frame["t"]==0)
    counts["distinct_strict_geometries"]=len(geometries)
    assert counts["frames"]==json.loads((SURVEY/"twin-audit-2400.json").read_bytes())["counts"]["all_opposite_pair"]
    put(SURVEY/"twin-conflicts-2400.json",encode(dict(counts=counts,cases=cases,
        independent_physics=digest(HERE/"verify-wave4/review.py"),search=digest(HERE/"audit_twins.py"))))
    print(counts,flush=True)


if __name__=="__main__":main()
