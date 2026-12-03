"""Recompute the four E51 dev scores, paired outcomes, intervention frequency and frozen SHA."""
from collections import Counter
import json
from pathlib import Path
from repeat_plans import ROOT, DEV, DEV_HASH, read_lines, load_json, save, sha

assert sha(DEV) == DEV_HASH
names = {r["name"] for r in read_lines(DEV)}
exp = ROOT / "results/E-0051"
run = exp / "runs"
phase = exp / "evaluation/PP05"
def indexed(path):
    rows = read_lines(path)
    assert len(rows) == len(names) == 100
    d = {r["name"]:r for r in rows}
    assert d.keys() == names
    return d

tags = ["PP03p-u02", "PP03-u08", "PP03-u16", "PP03-u24"]
def rows(tag):
    return indexed(run/(tag+"-dev.jsonl"))
def score(d):
    return sum(r["status"]=="SUCCESS" for r in d.values())
scores = {tag:score(rows(tag)) for tag in tags}
best = max(tags,key=scores.get)
handoff = load_json(run/"PP05-handoff.json")
assert best == handoff["selected"]["tag"]
assert sha(run/"frozen.pt") == sha(run/(best+".pt")) == handoff["weights"]["sha256"]
actual = indexed(phase / "dev.jsonl")
expected = rows(best)
assert all(actual[n]["moves"] == expected[n]["moves"] for n in names)
sup = load_json(run/"PP02-selected.json")["tag"]
controls = {}
for tag in ["PP00-reference","PP00-before","PP02-g40","PP02-g90","PP04-mixed","PP04-pinned"]:
    d = rows(tag)
    controls[tag] = dict(success=score(d),
        gained=sum(actual[n]["success"]>d[n]["success"] for n in names),
        lost=sum(actual[n]["success"]<d[n]["success"] for n in names),
        different=sum(actual[n]["moves"]!=d[n]["moves"] for n in names))
changed = sum(r["counts"].get("changed_address",0) for r in expected.values())
steps = sum(r["steps"] for r in expected.values())
out = dict(scores=scores,selected=best,weights=sha(run/"frozen.pt"),selected_supervised=sup,paired=controls,
           changed_address=changed,steps=steps,family=dict(Counter(r["family"] for r in actual.values() if r["success"])),
           source_sha={tag:sha(run/(tag+"-dev.jsonl")) for tag in [*tags,*controls]},script=sha(Path(__file__)))
save(phase/"comparison-independent.json",out)
print(json.dumps({k:v for k,v in out.items() if k not in ("source_sha","script")}))
