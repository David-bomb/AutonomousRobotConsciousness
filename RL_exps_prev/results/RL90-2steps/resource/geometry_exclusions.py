"""Export only geometry fingerprints, without map contents or evaluation outcomes."""
from pathlib import Path
import json
import re

here=Path(__file__).resolve().parent
root=Path("C:/Users/David/University/Diplom")
inputs=[root/p for p in ("results/ARC-dot/source/ARC-stress-100/maps.jsonl","results/E-0007/fresh.jsonl",
    "results/E-0009/fresh.jsonl","results/E-0016/data/train.jsonl","results/E-0016/data/dev.jsonl",
    "results/E-0016/sequence/train.jsonl","results/E-0016/sequence/spatial/large.jsonl")]
for project in here.parent.glob("diplom-rl90*"):
    if project==here:continue
    for p in project.rglob("*.jsonl"):
        if "work" in p.parts or "release" in p.parts:continue
        # Admit only actual input banks. Reports and action streams are excluded.
        with p.open(encoding="utf-8-sig") as f:first=f.readline()
        if not first:continue
        try: item=json.loads(first)
        except ValueError:continue
        if isinstance(item,dict) and all(key in item for key in ("grid","geometry","fuel","health")):inputs.append(p)
geometry=set()
for p in inputs:
    with p.open(encoding="utf-8-sig") as f:
        for line in f:
            key=json.loads(line)["geometry"]
            assert re.fullmatch("[a-f0-9]{64}",key)
            geometry.add(key)
dst=here/"excluded-before-budget.txt"
temp=dst.with_suffix(".partial")
temp.write_bytes(("\n".join(sorted(geometry))+"\n").encode())
temp.replace(dst)
print(len(geometry),len(inputs),flush=True)
