"""Recompute O08d preallocation and reuse using saved map names, without episodes."""
import json
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
def read(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]
train=read(arm.parent/"E-0020/train-extra/train.jsonl")
former=read(r/"O04d-train.jsonl")
j01=read(r/"O01d-trips.jsonl")
initial=[t["name"] for t in former]
old={t["name"] for t in read(r/"O02-train.jsonl")}
held={t["name"] for t in j01 if t["split"]=="diagnostic"}
exclude=set(initial)|old|held
fresh=[t["name"] for t in train if t["name"] not in exclude]
order=np.random.default_rng(29008).permutation(fresh).tolist()
groups={"fit":initial+order[:1320],"cal":order[1320:1620],"rl":order[1620:2004]}
last={t["name"] for t in j01}
counts={k:{"n":len(g),"overlap_O02_RL":len(set(g)&old),"overlap_J01t":len(set(g)&last)} for k,g in groups.items()}
assert [len(g) for g in groups.values()]==[1800,300,384] and len(set.union(*(set(g) for g in groups.values())))==2484
assert all(not held.intersection(g) for g in groups.values())
delta=Counter(p["delta"] for t in former for p in t["forks"] if p["step"]==0)
out=dict(groups=counts,initial_pairs=delta,eligible=len(fresh),hash_ordered_names={
   k:hashlib.sha256(("\n".join(g)+"\n").encode()).hexdigest() for k,g in groups.items()})
with (arm/"evaluation/start-split.json").open("x",encoding="utf-8") as file:
    json.dump(out,file,indent=2)
print(out)
