"""Run the registered CPU replay only after selection from all three K03P checkpoints."""
import json
import os
from pathlib import Path
import sys
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import torch

arm=Path(__file__).resolve().parents[1]
results=arm.parent
r=arm/"runs"
sys.path.insert(0,str(results/"E-0025/evaluation"))
from repeat_dev import DEV_HASH, OBS_HASH, execute, keyed, rows, sha, save

card=results.parent/"docs/experiments/E-0037-parameter-exploration.md"
assert "| K04 |" in card.read_text(encoding="utf-8")
meta=json.loads((r/"K03P/inputs.json").read_bytes())
assert meta["tag"]=="K03P" and meta["banks"]["dev"]==DEV_HASH
meta_scores=rows(r/"K03P/scores.jsonl")
tags=["head-020","head-050","head-100"]
assert [item["tag"] for item in meta_scores]==tags
scores={}
for row in meta_scores:
    trace=keyed(rows(r/"K03P"/(row["tag"]+".jsonl")))
    successes=[v for v in trace.values() if v["status"]=="SUCCESS"]
    score=(len(successes),-sum(v["steps"] for v in successes))
    assert score==(row["score"],-row["successful_steps"])
    scores[row["tag"]]=score
winner=max(tags,key=scores.get)
wt=r/"K03P/frozen.pt"
ref=r/"K03P"/(winner+".jsonl")
assert sha(wt)==sha(r/"K02P"/(winner+".pt"))
pin={arm/n:h for n,h in meta["code"].items()}
g05=results/"E-0021/conditional/runs/dagger-frozen.pt"
pin[g05]=meta["base_sha"]
pin[results/"E-0018/policy.py"]=OBS_HASH
assert all(sha(p)==h for p,h in pin.items())
base=torch.load(g05,weights_only=True,map_location="cpu")
frozen=torch.load(wt,weights_only=True,map_location="cpu")
assert all(torch.equal(frozen["guard."+k],v) for k,v in base.items())
pin.update({p:sha(p) for p in (wt,ref)})
physics={n:sha(results.parent/"maze"/(n+".py")) for n in ("environment","levels","grid","memory","interface")}
rel=lambda p:p.relative_to(results).as_posix()
intake=arm/"evaluation/k04-inputs.json"
save(intake,dict(arm=arm.name,run="K04",actor=rel(arm/"policy_impl.py"),weights=rel(wt),reference=rel(ref),
    registration=sha(card),selected=winner,scores=scores,physics=physics,inputs={rel(p):h for p,h in pin.items()}))
execute(intake)
assert all(sha(results.parent/"maze"/(n+".py"))==h for n,h in physics.items())
save(intake.parent/"K04/verified-runtime.json",dict(physics=physics,guard_tensors=len(base),driver=sha(Path(__file__))))
