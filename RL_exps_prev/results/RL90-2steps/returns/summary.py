"""Paired full-trip results or scope of physical one-step changes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def summarize(path):
    rows=[json.loads(s) for s in path.read_bytes().splitlines()]
    if not rows:
        return {}
    assert len({r["geometry"] for r in rows})==len(rows)
    base=Counter(r["baseline"]["status"] for r in rows)
    summary=dict(n=len(rows),baseline=dict(base),sha256=sha256(path.read_bytes()).hexdigest())
    if "branches" in rows[0]:
        count=Counter()
        for r in rows:
            rescue=False
            harmful=False
            for point in r["branches"]:
                count["choices"]+=len(point["outcomes"])
                count["prefixes"]+=1
                wins=[o[0]=="SUCCESS" for o in point["outcomes"].values()]
                if any(wins) and not all(wins):
                    count["informative_prefixes"]+=1
                    if r["baseline"]["status"]=="SUCCESS":
                        harmful=True
                    else:
                        rescue=True
            count["maps_with_one_step_rescue"]+=rescue
            count["maps_with_one_step_loss"]+=harmful
        summary["counterfactuals"]=dict(count)
    else:
        summary["policies"]={}
        for name in rows[0]["trips"]:
            outcomes=Counter()
            for r in rows:
                b,c=r["baseline"],r["trips"][name]
                outcomes[c["status"]]+=1
                outcomes["gain"]+=c["status"]=="SUCCESS" and b["status"]!="SUCCESS"
                outcomes["loss"]+=c["status"]!="SUCCESS" and b["status"]=="SUCCESS"
                outcomes["late"]+=c["activated"] is not None
                outcomes["map_changes"]+=bool(c["changes"])
            summary["policies"][name]=dict(outcomes)
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("filename")
    ap.add_argument("--save",action="store_true")
    args=ap.parse_args()
    path=HERE/args.filename
    body=json.dumps(summarize(path),indent=2)
    print(body)
    if args.save:
        path.with_suffix(".summary.json").write_text(body)
