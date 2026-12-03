"""Summarize sealed measurements and hash every file needed for an independent replay."""
from data81 import *
from dev81 import REF,REF_SHA

def main():
    s=read(RUN/"M01/result.json");ca=read(RUN/"M02/result.json");m4=read(RUN/"M04/result.json");p=read(RUN/"M04/pairs.json")
    h=read(RUN/"M00/split.json");names={k:{v["name"] for v in group} for k,group in h["groups"].items()}
    assert len(set.union(*names.values()))==sum(map(len,names.values())) and not set(h["old_names"])&set.union(*names.values())
    maps1=lines(RUN/"M01/maps.jsonl");maps2=lines(RUN/"M02/maps.jsonl")
    assert {v["name"] for v in maps1}==names["C"] and {v["name"] for v in maps2}==names["H"]
    train={}
    for tag in ("M03p","M03t"):
        r=read(RUN/tag/"result.json");rr=lines(RUN/tag/"episodes.jsonl");uu=lines(RUN/tag/"updates.jsonl")
        assert len(rr)==len(set(v["name"] for v in rr))==r["N"] and len(uu)==r["N"]//8
        assert [v["name"] for v in rr]==[v["name"] for v in h["groups"]["pilot" if tag=="M03p" else "train"][:r["N"]]]
        train[tag]=r
    actual=lines(RUN/"M01/actual-logits.jsonl")
    ties={tag:sum(len(row["variants"][tag]["ties"])>1 for row in actual) for tag in actual[0]["variants"]}
    scenarios={sg:{k:len(v) for k,v in [("distinct_counts",set(n for _,n in curve)),("change_points",curve)]}
               for sg,curve in read(RUN/"M01/curves.json").items()}
    hist=read(RUN/"M01/thresholds.json")
    for sg,rr in hist.items():
        scenarios[sg].update(never_switch=sum(not r["events"] for r in rr),nonmonotone_roots=sum(any(d<0 for _,d in r["events"]) for r in rr),
                            largest_band=max(r["scanned"] for r in rr))
    chosen=m4["positive"];vs=m4["variants"]
    metrics=dict(calibration=s,held=ca,train=train,dev=m4,pairs=p,budget=read(RUN/"budget.json"),
         ties_at_scale_in_C=ties,curves=scenarios,old_excluded=len(h["old_names"]),
         thresholds=dict(calibration_15=all(abs(s["scales"][sg+"15"]["rate"]-.15)<=.02 for sg in "PN"),
            causal_sign=ca["primary"],calibrated_vs_original=vs[chosen]["success"]>=vs["C1"]["success"]+1,
            rl_vs_own=vs["RL"]["success"]>=vs[chosen]["success"]+1))
    write(HERE/"metrics.json",metrics)
    primary=set(p for p in RUN.rglob("*") if p.is_file())
    primary.update([*HERE.glob("*.py"),HERE/"protocol.md",HERE/"review-response.md",HERE/"metrics.json",
                     HERE/"hypothesis.md",START,REF,R/"E-0018/policy.py",*A72.glob("*.py"),*(ROOT/"maze").glob("*.py")])
    primary.update(ROOT/k for k in h["archive_pins"])
    primary.update([FIT,OLD])
    manifest=dict(experiment="E-0081",reference=f"results/E-0081/runs/M04/{m4['frozen']}.jsonl",
         selected=m4["frozen"],calibrated=chosen,scale=m4["scale"],weights="results/E-0081/runs/M04/selected.pt",sha=m4["sha"],
         base=START.relative_to(ROOT).as_posix(),base_sha=START_SHA,entry="results/E-0081/actor81.py:load_policy",
         dev_path=DEV.relative_to(ROOT).as_posix(),dev_sha=PINS[DEV],original_reference_sha=REF_SHA,
         files={v.relative_to(ROOT).as_posix():sha(v) for v in sorted(primary)})
    write(HERE/"handoff.json",manifest)
    print("M05 freeze",m4["frozen"],m4["sha"],len(primary))
if __name__=="__main__":main()
