"""Paired dev outcomes and activation audit from frozen H00-H03 traces."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
TARGET={"baffles","terraces"}


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def dev(path):
    items=rows(path)
    assert len(items)==100 and len({r["name"] for r in items})==100
    return {r["name"]:r for r in items}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contrast(a,b):
    assert a.keys()==b.keys()
    out={}
    for group in ("all","target","other"):
        included=[n for n in a if group=="all" or (a[n]["family"] in TARGET)==(group=="target")]
        wins=[n for n in included if not a[n]["success"] and b[n]["success"]]
        losses=[n for n in included if a[n]["success"] and not b[n]["success"]]
        out[group]=dict(wins=wins,losses=losses,
                        changed_traces=sum(a[n]["moves"]!=b[n]["moves"] for n in included))
    return out


def describe(items):
    report={}
    for fam in sorted({r["family"] for r in items.values()})+["all","target","other"]:
        group=[r for r in items.values() if fam=="all" or r["family"]==fam or
               (fam=="target" and r["family"] in TARGET) or (fam=="other" and r["family"] not in TARGET)]
        report[fam]=dict(n=len(group),success=sum(r["success"] for r in group),
                         steps=sum(r["steps"] for r in group),
                         active_cases=sum(len(r["active"].strip("0"))>0 for r in group),
                         barrier_steps=sum(r["active"].count("1") for r in group),
                         lane_steps=sum(r["active"].count("2") for r in group),
                         changed_actions=sum(r["changes"] for r in group),
                         changed_cases=sum(r["changes"]>0 for r in group))
    return report


def main():
    selection=json.loads((RUNS/"H02/selected.json").read_text())
    tag="rl-%02d"%selection["update"]
    cases={"off":dev(RUNS/"H03/off.jsonl"),"initial":dev(RUNS/"H00/initial.jsonl"),
           "imitation":dev(RUNS/"H01/imitation.jsonl"),"rl":dev(RUNS/"H02"/(tag+".jsonl")),
           "no_sensors":dev(RUNS/"H03/no_sensors.jsonl")}
    old=dev(HERE.parents[1]/"E-0020/itinerary/runs/I02/rl-08.jsonl")
    exact=sum(old[n]["moves"]==r["moves"] and old[n]["status"]==r["status"] for n,r in cases["off"].items())
    assert exact==100
    assert digest(RUNS/"H02/frozen.pt")==selection["weights"]
    report=dict(weights=selection,exact_i02_traces=exact,
                stages={stage:describe(items) for stage,items in cases.items()},
                pairs={f"{a}_to_{b}":contrast(cases[a],cases[b]) for a,b in (
                    ("off","initial"),("initial","imitation"),("imitation","rl"),("off","rl"),("no_sensors","rl"))})
    (HERE/"paired.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Selected",selection)
    for stage,families in report["stages"].items():
        print(stage,families["all"]["success"],families["target"]["success"],families["other"])
    for pair,groups in report["pairs"].items():
        print(pair,{k:(len(v["wins"]),len(v["losses"]),v["changed_traces"]) for k,v in groups.items()})
    sources=[*HERE.glob("*.py"),*HERE.glob("*.md"),HERE/"paired.json"]
    manifest={p.relative_to(HERE).as_posix():digest(p) for p in sorted(sources+[p for p in RUNS.rglob("*") if p.is_file()])}
    manifest["../../E-0020/itinerary/policy_impl.py"]=digest(HERE.parents[1]/"E-0020/itinerary/policy_impl.py")
    manifest["../../E-0018/policy.py"]=digest(HERE.parents[1]/"E-0018/policy.py")
    (HERE/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

