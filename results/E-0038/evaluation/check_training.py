"""Reconcile W ablations, paired training returns, eligibility and published snapshots."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
sys.path.insert(0,str(arm.parent/"E-0025/evaluation"))
from repeat_dev import keyed, paired, rows, sha, save
ev=arm/"evaluation"
intake=json.loads((ev/"w04-inputs.json").read_bytes())
tag=intake["selected"]
sources={n:keyed(rows(r/n/"initial.jsonl")) for n in ("W00","W01u","W01i")}
sources["W03"]=keyed(rows(r/"W03"/(tag+".jsonl")))
archive=keyed(rows(arm.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl"))
assert not paired(archive,sources["W00"])["changed"]
independent=keyed(rows(ev/"W04/outcomes.jsonl"))
assert not paired(sources["W03"],independent)["changed"]
summary={}
for stage,trace in sources.items():
    families={}
    for f in sorted({v["family"] for v in trace.values()}):
        vs=[v for v in trace.values() if v["family"]==f]
        counts=Counter()
        for v in vs:
            assert sum(v["geometry"].values())==v["steps"]
            counts.update(v["geometry"])
        families[f]=dict(success=sum(v["success"] for v in vs),changed=sum(v["changed"] for v in vs),
            maps_changed=sum(v["changed"]>0 for v in vs),geometry=counts)
    summary[stage]=dict(success=sum(v["success"] for v in trace.values()),target=sum(families[f]["success"] for f in ("trees","mazes")),families=families)
pairs={a+" -> "+b:paired(sources[a],sources[b]) for a,b in (("W00","W01i"),("W01u","W01i"),("W01i","W03"),("W00","W03"),("W01u","W03"))}
steps=[v for name in ("W02P","W02T") for v in rows(r/name/"updates.jsonl")]
train=[v for name in ("W02P","W02T") for v in rows(r/name/"train.jsonl")]
assert len(steps)==40 and len(train)==400
bank=arm.parent/"E-0020/train-extra/train.jsonl"
assert sha(bank)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
cases={v["name"]:v for v in rows(bank)}
sys.path.insert(0,str(arm.parents[1]))
from maze.grid import wave
from maze.interface import Move
from maze.levels import Level
directions=tuple(m.value for m in Move)
@lru_cache(maxsize=400)
def goal_distance(name):
    row=cases[name]
    level=Level.parse("\n".join([name,f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    return level.start,{p:d for p,d,_ in wave(level.grid,[level.goal])}

def reward_from_commands(t):
    start,dist=goal_distance(t["name"])
    dx,dy=zip(*(directions[int(d)] for d in t["moves"]))
    end=start[0]+sum(dx),start[1]+sum(dy)
    assert (dist[end]==0)==bool(t["success"])
    progress=(dist[start]-dist[end])/max(1,dist[start])
    return t["success"]+.10*max(-1.,min(1.,progress))-.001*min(t["steps"],150)
for i,st in enumerate(steps):
    trip=train[10*i:10*(i+1)]
    assert len({v["control"]["family"] for v in trip})==10
    for t,adv in zip(trip,st["advantages"],strict=True):
        a,b=t["control"],t["sampled"]
        assert t["update"]==st["update"]==i+1 and a["name"]==b["name"] and a["family"]==b["family"]==cases[a["name"]]["family"]
        assert adv==t["advantage"]==b["reward"]-a["reward"]
        assert all(len(v["moves"])==v["steps"] and v["success"]==int(v["status"]=="SUCCESS") for v in (a,b))
        assert all(abs(v["reward"]-reward_from_commands(v))<1.e-12 for v in (a,b))
changed=[u for u in steps if u["weights"]]
outcomes=Counter(t["sampled"]["success"]-t["control"]["success"] for t in train)
report=dict(dev=summary,pairs=pairs,training=dict(pairs=len(train),unique_maps=len({v["sampled"]["name"] for v in train}),
    binary_delta=outcomes,nonzero_advantage=sum(v["advantage"]!=0 for v in train),weight_updates=len(changed),first=changed[0] if changed else None))
save(ev/"w-comparison.json",report)
print([(k,v["success"],v["target"]) for k,v in summary.items()],[(k,v["gained"],v["lost"],v["changed"]) for k,v in pairs.items()],outcomes)
