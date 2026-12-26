"""V69-MATH-1. Compare implementation to the independent step counter and PMF."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from v_stocks import consume

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE.parent),str(ROOT / "results/E-0018"),str(ROOT)]
from stocks import thresholds, outcome, pmf


def main():
    ref=json.loads((HERE/"V69-MATH-1-oracle.json").read_bytes())
    comparisons=[]
    for label, case in ref["cases"].items():
        tape=case["tape"]
        status,end=case["maximum"]
        actual=thresholds(dict(status=status,events=tape[:end]))
        error=0
        for f in range(1,101):
            for h in range(1,101):
                if outcome(tape[:end],f,h,status)!=consume(tape,f,h):
                    error+=1
        comparisons.append(dict(label=label, actual=actual, reference=case["lower"], differences=error,
                                same_threshold=(list(actual) if actual is not None else None)==case["lower"]))
    source=HERE.parent/"runs/ST69-LAW/laws.jsonl"
    train=ROOT/"results/E-0020/train-t01/train.jsonl"
    gold=sha256(train.read_bytes()).hexdigest()=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert gold
    panel={r["name"]:r for r in map(json.loads,source.read_bytes().splitlines())}
    bank={r["name"]:r for r in map(json.loads,train.read_bytes().splitlines()) if r["name"] in panel}
    max_error=0.; worst=None
    for name,row in panel.items():
        for spec in row["laws"]:
            values=np.array([sum(1/(u-spec["lo"]+1) for u in spec["ends"] if spec["lo"]<=i<=u)/len(spec["ends"])
                             for i in range(101)])
            err=float(np.abs(pmf(spec)-values).max())
            if err>max_error:max_error=err;worst=(name,spec["kind"])
            stock=bank[name]["fuel" if spec["kind"]=="F" else "health"]
            assert values[stock]>0
    ok=all(r["differences"]==0 and r["same_threshold"] for r in comparisons) and len(panel)==len(bank)==480 and max_error<1e-12
    out=dict(ok=ok, comparisons=comparisons, specs=2*len(panel), maximum_error=max_error, worst=worst,
             law_hash=sha256(source.read_bytes()).hexdigest())
    with (HERE/"V69-MATH-1-decoder.json").open("x", encoding="utf-8") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out))
    return not ok


if __name__=="__main__":
    raise SystemExit(main())
