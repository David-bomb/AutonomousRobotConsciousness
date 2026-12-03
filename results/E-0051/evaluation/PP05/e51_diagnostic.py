"""Read the same E51 train diagnostic snapshots for joint and mixed, weighting each map once."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
from repeat_plans import ROOT, read_lines, save, sha

source = ROOT / "results/E-0051/runs/PP02-diagnostic.jsonl"
entries = read_lines(source)
by_mode = defaultdict(dict)
for r in entries:
    key = (r["bank"],r["name"],r["step"])
    mode = by_mode[r["mode"]]
    assert key not in mode
    mode[key] = r
assert by_mode["joint"].keys() == by_mode["mixed"].keys()
maps = {(b,n) for b,n,s in by_mode["joint"]}
assert len(maps)==160
stats = {}
for mode,group in by_mode.items():
    by_map = defaultdict(list)
    for (bank,name,step),r in group.items():
        by_map[(bank,name)].append(r["brier"])
    legs={}
    for leg in ("leg2","leg3"):
        legs[leg] = [sum(r["coverage"][leg][i] for r in group.values()) for i in (0,1)]
    stats[mode] = dict(maps=len(by_map),views=len(group),brier=mean(mean(v) for v in by_map.values()),
                       single_world=sum(r["coverage"]["worlds"]==1 for r in group.values()),legs=legs)
equal = [k for k,r in by_mode["joint"].items() if r["coverage"]["worlds"]==1]
assert all(abs(by_mode["joint"][k]["brier"]-by_mode["mixed"][k]["brier"])<1e-8 for k in equal)
out=dict(stats=stats,delta=stats["joint"]["brier"]-stats["mixed"]["brier"],source=sha(source),script=sha(Path(__file__)))
save(Path(__file__).with_name("e51-diagnostic.json"),out)
print(out)
