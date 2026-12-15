"""Compare all eleven G02 fields, including independently reconstructed episode reward."""
from pathlib import Path
import json
from check_archive import EXP, digest, rows, read

out = EXP/"evaluation/G03"
run = EXP/"runs"
pick = read(run/"G02/selection.json")
tag = f"rl-{pick['update']:02}"
actual_path = out/(tag+"-dev.jsonl")
author_path = run/"G02"/(tag+".jsonl")
ref = {r["name"]:r for r in rows(author_path)}
observed = rows(actual_path)
assert len(observed) == len(ref) == len({r["name"] for r in observed}) == 100
assert set(ref) == {r["name"] for r in observed}
checks = {}
for r in observed:
    r["reward"] = int(r["status"]=="SUCCESS") - .001*min(r["steps"],150)
    assert r.keys()==ref[r["name"]].keys(), r.keys() ^ ref[r["name"]].keys()
    for field,value in r.items():
        assert value == ref[r["name"]][field], (r["name"],field)
        checks[field] = checks.get(field,0)+1
pairs = {}
for name,path in {"G00-off":run/"G00/off.jsonl","G00-supervised":run/"G00/supervised.jsonl",
                  "G02-rl32":run/"G02/rl-32.jsonl"}.items():
    d={r["name"]:r for r in rows(path)}
    pairs[name]=dict(gained=sum(r["success"]>d[r["name"]]["success"] for r in observed),
                     lost=sum(r["success"]<d[r["name"]]["success"] for r in observed),
                     different_commands=sum(r["moves"]!=d[r["name"]]["moves"] for r in observed),
                     different_indexes=sum(r["expert"]!=d[r["name"]]["expert"] for r in observed))
verdict=dict(fields=checks,paired=pairs,author=digest(author_path),independent=digest(actual_path),script=digest(Path(__file__)))
with (out/"all-fields.json").open("x",encoding="utf-8") as file:
    json.dump(verdict,file,indent=2)
print(verdict)
