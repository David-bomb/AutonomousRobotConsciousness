"""Verify the independently produced replay and pin the files used by the report."""
from pathlib import Path
import hashlib
import json
d=Path(__file__).resolve().parent
r=d/"runs/registered"
peer=d/"evaluation/JM06"
def load(p): return json.loads(p.read_bytes())
def rows(p): return [json.loads(v) for v in p.read_bytes().splitlines()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=load(peer/"manifest.json")
h=load(r/"JM06-handoff.json")
assert manifest["handoff"]==sha(r/"JM06-handoff.json")
assert manifest["weights"]==sha(r/"frozen.pt")==h["weights"]["sha256"]
href=Path(h["reference"]["path"])
ref={v["name"]:v for v in rows(href)}
assert manifest["reference"]==sha(href)
rep=rows(peer/"dev.jsonl")
assert len(rep)==len({v["name"] for v in rep})==len(ref)==100
fields=["steps","moves","status","success","repairs","refuels"]
matched=sum(all(v[k]==ref[v["name"]][k] for k in fields) for v in rep)
assert matched==100
out=dict(score=sum(v["success"] for v in rep),matched=matched,commands=sum(v["steps"] for v in rep),
         link="evaluation/JM06/dev.jsonl",sha256=sha(peer/"dev.jsonl"),independent_manifest=sha(peer/"manifest.json"))
verification=load(peer/"verification.json")
assert verification["n"]==matched and verification["score"]==out["score"] and not verification["mismatches"]
assert verification["raw"]==out["sha256"]
for name in ["verdict.md","verification.json"]:
    if (peer/name).exists():
        out["link"]="evaluation/JM06/"+name
        break
(r/"independent-result.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(out)
