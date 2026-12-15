"""Verify the frozen O10 handoff and run the registered E-0018 dev replay once."""
import json
import os
from pathlib import Path
import sys

arm=Path(__file__).resolve().parents[1]
results=arm.parent
sys.path.insert(0,str(results/"E-0025/evaluation"))
from repeat_dev import DEV, DEV_HASH, execute, keyed, rows, save, sha

card=results.parent/"docs/experiments/E-0029-station-identity.md"
assert "OV03" in card.read_text(encoding="utf-8")
tag="OV03"
r=arm/"runs"
handoff=r/"O10-handoff.json"
spec=json.loads(handoff.read_bytes())
winner=max((4,8,12),key=lambda i:sum(v["success"] for v in keyed(rows(r/f"O10-u{i:02}-dev.jsonl")).values()))
assert spec["selected"]["tag"]==f"O10-u{winner:02}"
actor=arm/"start/policy_impl.py"
weights=r/"start-frozen.pt"
ref=r/f"O10-u{winner:02}-dev.jsonl"
assert [Path(spec[k]["path"]) for k in ("module","weights","trace","data")]==[actor,weights,ref,DEV]
assert sha(r/f"O10-u{winner:02}.pt")==spec["selected"]["sha256"]==spec["weights"]["sha256"]
assert spec["data"]["sha256"]==DEV_HASH
pins={Path(x["path"]):x["sha256"] for x in [*spec["dependencies"],*[spec[k] for k in ("module","weights","trace","data","score")]]}
assert all(p.is_relative_to(results) or p.parent==results.parent/"maze" for p in pins)
assert all(sha(p)==h for p,h in pins.items())
relative=lambda p:p.relative_to(results).as_posix()
intake=arm/"evaluation/ov03-inputs.json"
save(intake,dict(arm=arm.name,run=tag,actor=relative(actor),weights=relative(weights),reference=relative(ref),
    registration=sha(card),handoff=sha(handoff),selected=spec["selected"],
    inputs={relative(p):h for p,h in pins.items() if p.is_relative_to(results)}))
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
execute(intake)
assert all(sha(p)==h for p,h in pins.items())
save(intake.parent/tag/"verified-runtime.json",dict(files={p.relative_to(results.parent).as_posix():h for p,h in pins.items()},
    driver=sha(Path(__file__))))
