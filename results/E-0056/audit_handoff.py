"""Verify all outcome fields against the already completed independent DS05 replay."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
runs = root / "runs"
checked = root / "evaluation/DS05"

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {v["name"]: v for v in records}
    assert len(result) == len(records) == 100
    return result

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    manifest = read(runs / "DS05-handoff.json")
    verdict = read(checked / "result.json")
    ref = Path(manifest["reference"]["path"])
    assert verdict["reference_sha256"] == sha(ref) == manifest["reference"]["sha256"]
    assert verdict["weight_sha256"] == sha(runs / "frozen.pt") == manifest["weights"]["sha256"]
    assert verdict["outcomes_sha256"] == sha(checked / "outcomes.jsonl")
    a, b = rows(ref), rows(checked / "outcomes.jsonl")
    assert a.keys() == b.keys()
    fields = ("name", "family", "status", "success", "steps", "moves", "refuels", "repairs")
    matches = sum(all(a[n][k] == b[n][k] for k in fields) for n in a)
    score = sum(v["success"] for v in b.values())
    commands = sum(len(v["moves"]) for v in b.values())
    assert matches == verdict["exact"] and score == verdict["score"] and commands == verdict["totals"]["steps"]
    result = dict(matched=matches, score=score, commands=commands, differences=verdict["differences"],
                  sha256_weights=verdict["weight_sha256"], link="evaluation/DS05/result.json")
    (runs / "independent-result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
