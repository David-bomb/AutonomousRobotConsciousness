"""Reconcile O-v2 recorded data and saved checkpoints, without executing any episode."""
from collections import Counter
from pathlib import Path
import sys
import json
import numpy as np
import torch

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
ev=arm/"evaluation"
sys.path.insert(0,str(arm.parent/"E-0025/evaluation"))
from repeat_dev import DEV, DEV_HASH, keyed, paired, rows, sha, save

def source(name):
    return json.loads((r/name).read_bytes())

def verify_labels():
    bank=arm.parent/"E-0020/train-extra/train.jsonl"
    assert sha(bank)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
    full={v["name"]:v for v in rows(bank)}
    held={v["name"] for v in rows(r/"O01d-trips.jsonl") if v["split"]=="diagnostic"}
    allowed=[n for n in full if n not in held]
    chosen=[allowed[i] for i in np.random.default_rng(29004).permutation(len(allowed))[:480]]
    trace=rows(r/"O04d-train.jsonl")
    assert [t["name"] for t in trace]==chosen and len(set(chosen))==480
    counts=Counter()
    map_counts=Counter()
    examples={}
    for row in trace:
        grid=full[row["name"]]["grid"]
        width=len(grid[0])
        assert row["steps"]==len(row["moves"]) and row["success"]==int(row["status"]=="SUCCESS")
        prev=-5
        assert len(row["forks"])<=4
        labels=set()
        for pair in row["forks"]:
            f=pair["step"]
            orig,alt=pair["original"],pair["alternative"]
            branches=pair["branch"]
            assert f-prev>=5 and pair["clone_verified"] and orig[0]!=alt[0] and orig[1]!=alt[1]
            assert grid[orig[0]//width][orig[0]%width]==grid[alt[0]//width][alt[0]%width] in "FR"
            assert row["moves"][:f]==branches["moves"][:f]
            assert int(row["moves"][f])==orig[1] and int(branches["moves"][f])==alt[1]
            assert branches["steps"]==len(branches["moves"]) and branches["success"]==int(branches["status"]=="SUCCESS")
            delta=branches["success"]-row["success"]
            assert delta==pair["delta"]
            assert len(pair["x"])==192 and np.isfinite(pair["x"]).all()
            counts[delta]+=1
            labels.add(delta)
            examples.setdefault(delta,dict(name=row["name"],step=f,original=orig,alternative=alt,
                   factual=row["status"],after=branches["status"]))
            prev=f
        map_counts.update(labels)
    result=dict(source_sha256=sha(r/"O04d-train.jsonl"),pairs=counts,maps_by_delta=map_counts,
      maps_without_dispute=sum(not t["forks"] for t in trace),maps_with_binary_changes=sum(any(p["delta"] for p in t["forks"]) for t in trace),
      examples=examples)
    save(ev/"outcome-labels.json",result)
    print(result)

def verify_dev():
    labels=json.loads((ev/"outcome-labels.json").read_bytes())
    assert labels["source_sha256"]==sha(r/"O04d-train.jsonl") and sha(DEV)==DEV_HASH
    pool=rows(r/"O04d-train.jsonl")
    trials=rows(r/"O06-train.jsonl")
    expected=[pool[i] for i in np.random.default_rng(29006).permutation(len(pool))[:192]]
    assert [t["name"] for t in trials]==[x["name"] for x in expected]
    assert all(t["baseline_return"]==.25+.5*x["success"] for t,x in zip(trials,expected,strict=True))
    stages=("O04b","O05s-t0","O05s-t12","O06-u04","O06-u08","O06-u16","O07p")
    bd=keyed(rows(DEV))
    streams={}
    totals={}
    for stage in stages:
        streams[stage]=episodes=keyed(rows(r/(stage+"-dev.jsonl")))
        assert set(bd)==set(episodes)
        switched=disputed=0
        for n,t in episodes.items():
            grid=bd[n]["grid"]
            w=len(grid[0])
            assert len(t["moves"])==t["steps"] and t["success"]==int(t["status"]=="SUCCESS")
            for idx,s0,a0,s1,a1,use,_ in t["disputes"]:
                assert s0!=s1 and a0!=a1 and grid[s0//w][s0%w]==grid[s1//w][s1%w] in "FR"
                assert int(t["moves"][idx])==(a1 if use else a0)
                switched+=use
                disputed+=1
        totals[stage]=dict(success=sum(t["success"] for t in episodes.values()),switches=switched,disputes=disputed,
            switched_maps=sum(any(q[5] for q in t["disputes"]) for t in episodes.values()),trace_sha=sha(r/(stage+"-dev.jsonl")))
    sup=max(stages[1:3], key=lambda s:(totals[s]["success"],-totals[s]["switches"],s=="O05s-t12"))
    rl=max(stages[3:6],key=lambda s:totals[s]["success"])
    assert sup==source("O05s-selected.json")["tag"] and rl==source("O06-selected.json")["tag"]
    assert sha(r/(sup+".pt"))==sha(r/"outcome-sup.pt") and sha(r/(rl+".pt"))==sha(r/"outcome-frozen.pt")
    wt=lambda name:torch.load(r/name,weights_only=True,map_location="cpu")
    parent=wt("frozen.pt")
    snapshots=[wt(s) for s in ("outcome-before.pt","outcome-sup.pt","outcome-frozen.pt")]
    assert all(torch.equal(t["joint."+k],v) for t in snapshots for k,v in parent.items())
    delta=[max(float((b[k]-v).abs().max()) for k,v in a.items() if k.startswith("gate.")) for a,b in zip(snapshots,snapshots[1:])]
    groups=[("O04b",sup),(sup,rl),("O07p",rl),("O04b","O07p")]
    pairs={a+" -> "+b:paired(streams[a],streams[b]) for a,b in groups}
    hist=keyed(rows(arm.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl"))
    assert not paired(hist,streams["O04b"])["changed"]
    updates=rows(r/"O06-updates.jsonl")
    grad=[u for u in updates if u["norm"]]
    assert grad and all(u["device"]=="cuda:0" and u["sha_after"]!=u["sha_before"] for u in grad)
    result=dict(scores=totals,selection=[sup,rl],pairs=pairs,weight_sha=sha(r/"outcome-frozen.pt"),
         train_rows=len(trials),train_success=sum(t["success"] for t in trials),first_rl=grad[0],max_gate_deltas=delta,
         source_hashes={p.name:sha(p) for p in (arm/"outcome").glob("*.py")})
    save(ev/"outcome-comparison.json",result)
    print(totals,[(k,v["gained"],v["lost"],v["changed"]) for k,v in pairs.items()],delta)

if __name__=="__main__":
    {"labels":verify_labels,"dev":verify_dev}[sys.argv[1]]()
