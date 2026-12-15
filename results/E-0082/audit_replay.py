"""Cross-check an independent run's saved physical routes with the actor handoff."""
import argparse
import hashlib
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=p/"runs"
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def mapping(f):
    items=[json.loads(line) for line in f.read_bytes().splitlines()]
    result={x["name"]:x for x in items}
    assert len(items)==len(result)==100 and all(x["steps"]==len(x["moves"]) for x in items)
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["OP05"])
    parser.add_argument("outcomes")
    parser.add_argument("verdict")
    args=parser.parse_args()
    outcomes=(p/args.outcomes).resolve();verdict=(p/args.verdict).resolve()
    reviewer_roots=(p/"evaluation",p/"verifier")
    assert all(any(f.is_relative_to(root) for root in reviewer_roots) for f in (outcomes,verdict)) and outcomes!=verdict
    manifest=json.loads((r/(args.phase+"-handoff.json")).read_bytes())
    ref=Path(manifest["reference"]["path"]);weight=Path(manifest["weights"]["path"])
    assert sha(ref)==manifest["reference"]["sha256"] and sha(weight)==manifest["weights"]["sha256"]
    assert verdict.is_file() and verdict.stat().st_size>0
    lhs=mapping(ref);rhs=mapping(outcomes);assert lhs.keys()==rhs.keys()
    fields=("name","family","status","success","steps","moves","refuels","repairs","covered","disagreements","switched","cache_misses")
    diffs=[dict(name=n,fields=[k for k in fields if lhs[n][k]!=rhs[n][k]]) for n in lhs if any(lhs[n][k]!=rhs[n][k] for k in fields)]
    doc=dict(score=sum(s["success"] for s in rhs.values()),matched=len(lhs)-len(diffs),commands=sum(s["steps"] for s in rhs.values()),
             differences=diffs,sha256_weights=sha(weight),sha256_reference=sha(ref),sha256_independent=sha(outcomes),
             link=verdict.relative_to(p).as_posix(),verdict_sha256=sha(verdict),outcomes=outcomes.relative_to(p).as_posix())
    (r/"independent-result.json").write_text(json.dumps(doc,indent=2),encoding="utf-8")
    print(doc)
if __name__=="__main__":main()
