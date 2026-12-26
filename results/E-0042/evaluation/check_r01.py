"""Verify R01 against S07 by map name and all registered primary fields."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
ROOT=BRANCH.parents[1]
OUT=HERE/"R01"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def entries(path):
    table=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(table)==100 and len({r["name"] for r in table})==100
    return {r["name"]:r for r in table}


def main():
    manifest=BRANCH/"handoff-manifest.json"
    assert digest(manifest)=="801e37951487e949835a7587fce748ccd6f138f6a12fbd1a7df4241adc9cd7cc"
    m=json.loads(manifest.read_bytes())
    assert all(digest(ROOT/k)==v for k,v in m["code_and_data"].items())
    reference=BRANCH/m["dev_reference"]
    path=OUT/"dev.jsonl"
    dev=entries(ROOT/"results/E-0018/data/dev.jsonl")
    got,expected=entries(path),entries(reference)
    assert set(dev)==set(got)==set(expected)
    matches=Counter()
    families=Counter({r["family"]:0 for r in dev.values()})
    statuses=Counter()
    differences=[]
    for name,r in got.items():
        assert r["family"]==dev[name]["family"] and len(r["moves"])==r["steps"] and set(r["moves"])<=set("01234567")
        assert r["success"]==(r["status"]=="SUCCESS")
        diff=[]
        for field in ("family","moves","status","success","steps","refuels","repairs"):
            matches[field]+=r[field]==expected[name][field]
            if r[field]!=expected[name][field]:
                diff.append(field)
        if diff:
            differences.append(dict(name=name,fields=diff))
        statuses[r["status"]]+=1
        families[r["family"]]+=r["success"]
    out=dict(phase="R01",original="S07",n=100,success=sum(families.values()),matches=matches,
             differences=differences,by_family=families,terminal=statuses,commands=sum(r["steps"] for r in got.values()),
             refuels=sum(r["refuels"] for r in got.values()),repairs=sum(r["repairs"] for r in got.values()),
             manifest_sha256=digest(manifest),weights_sha256=digest(BRANCH/m["weights"]),
             reference_sha256=digest(reference),trace_sha256=digest(path),audit_sha256=digest(Path(__file__)))
    with (OUT/"result.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
    print(out)
    assert not differences


if __name__=="__main__":
    main()
