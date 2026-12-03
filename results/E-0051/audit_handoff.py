"""Match the independent verifier's completed PP05 replay against the pinned selection."""
from pathlib import Path
import json
import hashlib
d=Path(__file__).resolve().parent
r=d/"runs";peer=d/"evaluation/PP05"
def load(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(v) for v in p.read_bytes().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    hand=load(r/"PP05-handoff.json")
    assert hand["weights"]["sha256"]==sha(r/"frozen.pt")
    path=peer/"dev.jsonl";rep=rows(path);reference=Path(hand["reference"]["path"])
    assert sha(reference)==hand["reference"]["sha256"]
    ref={v["name"]:v for v in rows(reference)}
    assert len(rep)==len({v["name"] for v in rep})==len(ref)==100
    fields=("steps","moves","status","success","repairs","refuels")
    assert all(all(v[k]==ref[v["name"]][k] for k in fields) for v in rep)
    score=sum(v["success"] for v in rep)
    out=dict(score=score,matched=100,commands=sum(v["steps"] for v in rep),raw_sha=sha(path),
             link="evaluation/PP05/dev.jsonl")
    for file in ("verdict.md","verification.json"):
        if (peer/file).is_file():
            out["link"]="evaluation/PP05/"+file
            break
    (r/"independent-result.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(out)
if __name__=="__main__":main()
