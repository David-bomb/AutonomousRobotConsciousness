"""Prepare a pinned public API replay and matched native per-map comparisons."""
import json
from collections import Counter
import numpy as np
from run import D,R,OUT,read,readlines,sha,source,save


def handoff():
    selected=read("PP03-selected.json")
    def desc(p):return dict(path=str(p),sha256=sha(p))
    paths=[D/n for n in ("maps_base.py","guard_base.py","direction_base.py","route_base.py",
                           "roads.cpp","roads.dll","plans.cpp","plans.dll")]
    paths+=[R/"results/E-0018/policy.py",*[R/"maze"/n for n in ("grid.py","memory.py","environment.py","levels.py","interface.py")]]
    manifest=dict(phase="PP05",selected=selected,module=desc(D/"policy_impl.py"),weights=desc(OUT/"frozen.pt"),
         dependencies=[desc(p) for p in paths],input=desc(source("dev")),
         reference=desc(OUT/(selected["tag"]+"-dev.jsonl")),score=desc(OUT/(selected["tag"]+"-score.json")),
         import_roots=[str(D),str(R/"results/E-0018"),str(R)],threads=1,device="cpu",seed=0,
         entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
         inference="100 complete E18-dev episodes, fresh environment and actor per map. Compare commands, statuses, lengths, services.")
    assert manifest["weights"]["sha256"]==selected["sha256"]
    save("PP05-handoff.json",manifest)


def summarize():
    final=read("PP03-selected.json")["tag"]
    sl=read("PP02-selected.json")["tag"]
    tags=["PP00-reference","PP00-before","PP02-g40","PP02-g90","PP03p-u02","PP03-u08","PP03-u16","PP03-u24","PP04-mixed","PP04-pinned"]
    scores={t:read(t+"-score.json") for t in tags}
    rows={t:{r["name"]:r for r in readlines(OUT/(t+"-dev.jsonl"))} for t in tags}
    def compare(t):
        s,f=rows[t],rows[final];assert len(s)==100 and s.keys()==f.keys()
        return dict(control=t,gains=[n for n in s if f[n]["success"]>s[n]["success"]],
                losses=[n for n in s if f[n]["success"]<s[n]["success"]],
                changed=[n for n in s if f[n]["moves"]!=s[n]["moves"]])
    train=readlines(OUT/"PP03p-train.jsonl")+readlines(OUT/"PP03-train.jsonl")
    banks={}
    for k in ("T00","T01"):
        r=[v for v in train if v["bank"]==k]
        banks[k]=dict(maps=len(r),sampled=sum(v["success"] for v in r),control=sum(v["control"]["success"] for v in r),
                      gains=sum(v["success"]>v["control"]["success"] for v in r),
                      losses=sum(v["success"]<v["control"]["success"] for v in r))
    address={}
    for t,b in rows.items():
        if t=="PP00-reference":continue
        ratios=[r["counts"].get("changed_address",0)/r["steps"] for r in b.values()]
        total=sum(r["steps"] for r in b.values())
        address[t]=dict(map_average=float(np.mean(ratios)),steps=total,changed=sum(r["counts"].get("changed_address",0) for r in b.values()),
                        any_changed_maps=sum(v>0 for v in ratios))
    save("comparison.json",dict(selected=final,supervised=sl,scores=scores,
         paired=[compare(t) for t in ("PP00-reference","PP00-before",sl,"PP04-mixed","PP04-pinned")],
         addresses=address,train=banks))
