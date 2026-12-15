from collections import Counter
import json
from pathlib import Path

here=Path(__file__).resolve().parent
paths={"I02":here/"runs/Z00/initial.jsonl","Z02":here/"runs/Z02/strength-0.5.jsonl"}
out={}
for name,path in paths.items():
    rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    detail=[]
    for r in rows:
        moves=r["moves"]
        tail=next((p for p in (2,4,6,8,10,12) if len(moves)>=max(20,4*p) and
                   all(moves[-i-1]==moves[-i-1-p] for i in range(max(20,4*p)-p))),None)
        detail.append(dict(name=r["name"],family=r["family"],status=r["status"],period=tail))
    out[name]=dict(periodic_failures=sum(bool(s["period"]) and s["status"]!="SUCCESS" for s in detail),
                   details=detail)
(here/"periodic-tails.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print({k:v["periodic_failures"] for k,v in out.items()})

