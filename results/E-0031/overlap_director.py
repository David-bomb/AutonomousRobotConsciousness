"""Post-hoc descriptive upper bounds from completed dev outcomes, without simulation."""
import json
from pathlib import Path
from collections import Counter

root=Path(__file__).resolve().parents[1]
paths={
"I02":"E-0020/itinerary/runs/I02/rl-08.jsonl","C00":"E-0020/completion/runs/C00-dev.jsonl",
"G05":"E-0021/conditional/runs/G05-u12-dev.jsonl","H01":"E-0021/barriers/runs/H01/imitation.jsonl",
"H11":"E-0021/gating/runs/H11-r1/tau-90.jsonl","Q":"E-0022/runs/Q02/epoch-12.jsonl",
"L":"E-0024/runs/L02/rl-04.jsonl","M":"E-0025/runs/M03/rl-04.jsonl","U":"E-0030/runs/U04/rl-04.jsonl",
"MX03":"E-0026/runs/MX03/episodes.jsonl","MX04":"E-0026/runs/MX04/episodes.jsonl",
"rooms":"E-0027/runs/Q05/u6/dev.jsonl"}
runs={};cases={}
for k,path in paths.items():
    rows=[json.loads(s) for s in (root/path).read_text(encoding="utf-8").splitlines()]
    runs[k]={r["name"] for r in rows if r["status"]=="SUCCESS"}
    if not cases:cases={r["name"]:r["family"] for r in rows}
    if set(cases)!={r["name"] for r in rows} or len(rows)!=100:raise ValueError(path)
family={f:{k:sum(cases[n]==f for n in v) for k,v in runs.items()} for f in sorted(set(cases.values()))}
out=dict(policies=paths,overall={k:len(v) for k,v in runs.items()},families=family,
         retrospective_family_upper=sum(max(v.values()) for v in family.values()),
         retrospective_map_upper=len(set.union(*runs.values())))
(Path(__file__).parent/"dev-overlap.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(out["retrospective_family_upper"],out["retrospective_map_upper"], {f:max(v.values()) for f,v in family.items()})

