"""Verify the registered W03 selection and execute W04 through the public entry point."""
import json
import os
from pathlib import Path
import sys
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import torch

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
results=arm.parent
sys.path.insert(0,str(results/"E-0025/evaluation"))
from repeat_dev import DEV_HASH, OBS_HASH, execute, keyed, rows, sha, save

card=results.parent/"docs/experiments/E-0038-tree-exits.md"
assert "| W04 |" in card.read_text(encoding="utf-8")
meta=json.loads((r/"W03/inputs.json").read_bytes())
assert meta["tag"]=="W03" and meta["banks"]["dev"]==DEV_HASH
tags=["rl-10","rl-25","rl-40"]
author=rows(r/"W03/scores.jsonl")
assert [t["tag"] for t in author]==tags
scores={}
for row in author:
    data=keyed(rows(r/"W03"/(row["tag"]+".jsonl")))
    good=[v for v in data.values() if v["status"]=="SUCCESS"]
    score=(len(good),sum(v["family"] in ("trees","mazes") for v in good))
    assert score==(row["score"],sum(row["families"].get(k,0) for k in ("trees","mazes")))
    scores[row["tag"]]=score
winner=max(tags,key=scores.get)
wt=r/"W03/frozen.pt"
ref=r/"W03"/(winner+".jsonl")
assert sha(wt)==sha(r/"W02T"/(winner+".pt"))
pins={arm/k:h for k,h in meta["code"].items()}
g05=results/"E-0021/conditional/runs/dagger-frozen.pt"
pins[g05]=meta["base"]
pins[results/"E-0018/policy.py"]=OBS_HASH
assert all(sha(p)==h for p,h in pins.items())
base=torch.load(g05,weights_only=True,map_location="cpu")
frozen=torch.load(wt,weights_only=True,map_location="cpu")
assert all(torch.equal(frozen["guard."+k],v) for k,v in base.items())
pins.update({p:sha(p) for p in (wt,ref)})
physics={n:sha(results.parent/"maze"/(n+".py")) for n in ("environment","levels","grid","memory","interface")}
rel=lambda p:p.relative_to(results).as_posix()
intake=arm/"evaluation/w04-inputs.json"
save(intake,dict(arm=arm.name,run="W04",actor=rel(arm/"policy_impl.py"),weights=rel(wt),reference=rel(ref),
    registration=sha(card),selected=winner,scores=scores,physics=physics,inputs={rel(p):h for p,h in pins.items()}))
execute(intake)
assert all(sha(results.parent/"maze"/(n+".py"))==h for n,h in physics.items())
save(intake.parent/"W04/verified-runtime.json",dict(physics=physics,guard_tensors=len(base),driver=sha(Path(__file__))))
