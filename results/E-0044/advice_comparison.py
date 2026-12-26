"""Join existing diagnostic labels and G05 commands. No environment or learned inference."""
import json
from collections import Counter
from pathlib import Path
out=Path(__file__).resolve().parent/"runs/registered"
def rows(name): return [json.loads(v) for v in (out/name).read_bytes().splitlines()]
rec={r["name"]:r for r in rows("JM01b-trips.jsonl") if r["group"]=="diagnostic"}
result={}
for mode in ("joint","independent","single"):
    counts=Counter()
    for r in rows("JM02d-observations.jsonl"):
        if r["truth"][3]<=0: continue
        a=int(rec[r["name"]]["moves"][r["step"]])
        base=bool(r["correct"][3] & (1<<a))
        advice=bool(r["modes"][mode]["filtered"]["hit"][3])
        counts["G05_"+str(int(base))+"_advice_"+str(int(advice))]+=1
    result[mode]=dict(counts)
(out/"advice-comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(result)
