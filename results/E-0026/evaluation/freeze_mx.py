"""Verify the registered MX06 intake without loading an actor or a map."""
import json
import sys
from pathlib import Path

arm=Path(__file__).resolve().parents[1]
results=arm.parent
sys.path.insert(0,str(results/"E-0025/evaluation"))
from repeat_dev import DEV_HASH, keyed, rows, sha, save

root=results.parent
run="MX06-dev-replay"
card=root/"docs/experiments/E-0026-specialists.md"
lock=arm/"source-lock.json"
manifest=json.loads((arm/"runs/MX03/manifest.json").read_bytes())
assert run in card.read_text(encoding="utf-8")
assert sha(lock)=="8097b7d14844b944a72e1c00c0b691bf508b2a97d9b722f0974fbe2973fada8f"
assert manifest["code"]==json.loads(lock.read_bytes()) and manifest["hash"]==DEV_HASH
pins={}
for name,digest in manifest["code"].items():
    path=root/name
    assert sha(path)==digest
    if path.is_relative_to(results):
        pins[path.relative_to(results).as_posix()]=digest
components={"I":"E-0020/itinerary/runs/I02/frozen.pt","H":"E-0021/barriers/runs/H01/imitation.pt",
            "L":"E-0024/runs/L02/frozen.pt","C":"E-0020/completion/runs/before.pt","G":"E-0021/gating/runs/H11-r1/teacher.pt"}
for key,path in components.items():
    assert sha(results/path)==manifest["weights"][key]
    pins[path]=manifest["weights"][key]
weights="E-0026/runs/MX02T/step-12.pt"
ref="E-0026/runs/MX03/episodes.jsonl"
assert sha(results/weights)==manifest["source_sha256"]=="ad4da188ba8e5bac8338484a6cf47bccab214df919c8d374c82da04d9a3e244c"
assert sha(results/ref)=="dda3623b13bf7001a38d2b53766c3338508d290769d992adcfcbf08074943644"
assert sum(v["success"] for v in keyed(rows(results/ref)).values())==59
pins.update({p:sha(results/p) for p in (weights,ref)})
save(arm/"evaluation/intake.json",dict(arm=arm.name,run=run,actor="E-0026/policy_impl.py",weights=weights,
     reference=ref,selected={"fixed_update":12,"components":components},registration_sha256=sha(card),inputs=pins))
