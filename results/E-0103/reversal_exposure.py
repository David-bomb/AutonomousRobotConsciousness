"""Сколько разворотов реально видела подготовка весов и какую награду они встречали в онлайн-GRPO."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from achieved_elite_data import MAPS,OUT as ACHIEVED
from archive_achieved_peak import PARENT
from elite_data import ARCHIVE
from frontier_data import FOLDER
from objectives import advantages
from policy_impl import MOVES
from observed_reversals import INVERSE
from protocol import HERE,course,digest,read
from service_achieved_goals import OUT as TRIPS
from service_goal_holdout import OUT as BANK

OUT=HERE/"reversal-exposure"


def trace(row,commands,record=None):
    ride=course.CourseRide(row)
    counts=Counter(steps=len(commands))
    for j,c in enumerate(commands,1):
        a=int(c)
        previous=ride.env.last_move
        if ride.env.moved:
            p=MOVES.index(previous)
            counts.update(previously_moved=1,reverse=a==INVERSE[p],straight=a==p)
        assert ride.step(a)[1]==(j==len(commands))
    actual=ride.record()
    if record is None: assert actual["success"]
    else: assert actual["commands"]==record["commands"] and actual["status"]==record["status"] and abs(actual["actual_return"]-record["actual_return"])<1e-8
    return counts


def bank_report(cases):
    totals=Counter()
    parents=defaultdict(lambda:defaultdict(list))
    for family,tid,c in cases:
        totals.update(c)
        totals.update(routes=1,has_reverse=c["reverse"]>0)
        parents[family][tid].append(c)
    balanced={k:mean(mean(mean(c[k]/c["steps"] for c in rides) for rides in maps.values())
                          for maps in parents.values()) for k in ("reverse","straight")}
    return dict(counts=totals,balanced_probability=balanced,parents=sum(len(m) for m in parents.values()))


def main():
    source=PARENT/"summary.json"
    frozen=read(source)
    sets=read(BANK/"pairs.json")
    spec=dict(code=digest(Path(__file__)),native_archive=digest(ARCHIVE/"success-inventory.json"),
              hindsight=digest(ACHIEVED/"data-registration.json"),service=digest(BANK/"pairs.json"),
              online=digest(source),native=digest(FOLDER/"train.json"),cuts=digest(HERE/"native-backtrack-loss/result.json"),
              design="Count actual immediate reversals after the previous successful movement on all 428 original positive routes, 1865 original hindsight routes and both sides of 140 physically reached service pairs. Estimate the exact expectation of one uniform family/parent/goal/time draw in each bank; D4 transformation preserves direction reversal. For every physical ride up to the actual 65550-command online34 snapshot, separate finish and failure and measure mean(A*action fraction) under original per-trajectory GRPO weighting. This statistic is an exposure coefficient, not a neural parameter gradient.")
    course.register(OUT/"registration.json",spec)
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    sets_report={}
    old=read(ARCHIVE/"success-inventory.json")["best"]
    sets_report["native428"]=bank_report((native[t]["family"],t,trace(native[t],r["commands"],r)) for t,r in old.items())
    achieved={r["task_id"]:r for group in read(MAPS/"train.json").values() for r in group}
    sources=read(MAPS/"sources.json")
    tids=read(ACHIEVED/"data-registration.json")["tasks"]
    sets_report["achieved1865"]=bank_report((achieved[t]["family"],sources[t]["task"],trace(achieved[t],sources[t]["audit_commands"])) for t in tids)
    service_sets=defaultdict(list)
    for t,pairs in sets["train_pairs"].items():
        src=read(TRIPS/"train"/(t+".json"))["pairs"]
        for pair,manifest in zip(src,pairs,strict=True):
            for band,k in manifest.items():
                ex=pair[band]
                assert ex["task"]["task_id"]==k and ex["record"]["success"]
                service_sets[band].append((native[t]["family"],t,trace(ex["task"],ex["record"]["commands"],ex["record"])))
    for k,cases in service_sets.items(): sets_report[k]=bank_report(cases)
    pool=read(HERE/"train-pools.json")
    pool.update(read(FOLDER/"train.json"))
    all_rows={r["task_id"]:r for group in pool.values() for r in group}
    online=defaultdict(Counter)
    signed=Counter()
    with (PARENT.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for i,line in enumerate(file,1):
            g=json.loads(line)
            rides=g["rides"]
            adv=advantages([r["actual_return"] for r in rides],"grpo",g["task"],{})
            for r,a in zip(rides,adv,strict=True):
                c=trace(all_rows[g["task"]],r["commands"],r)
                d=online["won" if r["success"] else "failed"]
                d.update(c)
                d.update(rides=1,has_reverse=c["reverse"]>0)
                for k in ("straight","reverse"): signed[k]+=a*c[k]/(len(rides)*c["steps"])
            if i==frozen["groups"]: break
    assert sum(c["steps"] for c in online.values())==frozen["commands"]
    expectation={k:.5*(sets_report["native428"]["balanced_probability"][k]+sets_report["achieved1865"]["balanced_probability"][k])
                 for k in ("reverse","straight")}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),banks=sets_report,original_mixture=expectation,
                    online=online,mean_advantage_times_fraction={k:v/frozen["groups"] for k,v in signed.items()}))
    print("Physical reversal exposure",expectation,"service",[(k,sets_report[k]["balanced_probability"]) for k in service_sets],
          "online",dict(online),flush=True)


if __name__=="__main__":
    main()
