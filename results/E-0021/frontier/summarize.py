"""Summarize logged F phases. No controller calls or simulation."""
import json
from collections import Counter

from pilot import CHECKPOINTS,HERE,RUNS,shared
from maze.grid import wave


def rows(path):
    data=[json.loads(line) for line in path.read_text().splitlines()]
    for r in data:
        assert len(r["moves"])==r["steps"] and set(r["moves"])<=set("01234567")
    return data


def pair(before,after):
    assert len(before)==len(after)==100 and [r["name"] for r in before]==[r["name"] for r in after]
    gains=[b["name"] for a,b in zip(before,after) if b["success"]>a["success"]]
    losses=[b["name"] for a,b in zip(before,after) if b["success"]<a["success"]]
    return dict(delta=len(gains)-len(losses),gained=gains,lost=losses)


def stats(data):
    return dict(n=len(data),success=sum(r["success"] for r in data),
                statuses=dict(Counter(r["status"] for r in data)),
                families={f:dict(Counter(r["status"] for r in data if r["family"]==f))
                          for f in sorted(set(r["family"] for r in data))},
                steps=sum(r["steps"] for r in data),growth=sum(r["growth_steps"] for r in data),
                stable_steps=sum(r["steps"]-r["growth_steps"] for r in data),
                stable_revisits=sum(r["stale_revisits"] for r in data),
                maps_with_revisit=sum(r["stale_revisits"]>0 for r in data),
                nondescending_stable=sum(r["nondescending_stable"] for r in data),
                no_terminal_steps=sum(r["no_terminal_steps"] for r in data),
                longest_stable_segment=max(r["longest_stable_segment"] for r in data),
                minimum_stable_descent=min(r["min_stable_descent"] for r in data if r["min_stable_descent"] is not None),
                repeated_fuel=sum(r["refuels"]>1 for r in data),repeated_repair=sum(r["repairs"]>1 for r in data))


if __name__=="__main__":
    selected=json.loads((RUNS/"E21-F02/summary.json").read_text())["selected"]
    data={"F00":rows(RUNS/"E21-F00/dev.jsonl"),"F03":rows(RUNS/"E21-F03/dev.jsonl")}
    for u in CHECKPOINTS:data[f"F02-u{u}"]=rows(RUNS/f"E21-F02/u{u}.jsonl")
    full=data[f"F02-u{selected}"]
    by_name={r["name"]:r for r in full}
    fail=[]
    for family,level in shared.bank("dev"):
        row=by_name[level.title]
        if row["success"]:continue
        ab=next(d for q,d,_ in wave(level.grid,[level.start]) if q==level.goal)
        missed="".join(k for k,cap,count in (("F",level.fuel,row["refuels"]),("R",2*level.health,row["repairs"]))
                       if cap<ab and count==0)
        exhausted_kind="F" if row["status"]=="EMPTY" else ("R" if row["status"]=="BROKEN" else "")
        visited={sym for step,sym in row["service_events"]}
        fail.append(dict(map=level.title,family=family,status=row["status"],missed_mandatory=missed,
                         exhausted_after_service=exhausted_kind in visited))
    train=rows(RUNS/"E21-F01/train.jsonl")
    up=[json.loads(s) for s in (RUNS/"E21-F01/updates.jsonl").read_text().splitlines()]
    assert len(up)==24 and len(train)==480 and sum(r["steps"] for r in train)==sum(r["steps"] for r in up)
    shared.save(HERE/"paired.json",dict(selected=selected,stats={k:stats(v) for k,v in data.items()},
                rl=pair(data["F00"],full),known_distance=pair(data["F03"],full),failures=fail,
                train=dict(n=len(train),steps=sum(r["steps"] for r in train),
                           status=dict(Counter(r["status"] for r in train)),first=up[0],
                           peak_reserved=max(r["peak_reserved"] for r in up),
                           peak_allocated=max(r["peak_allocated"] for r in up))))
