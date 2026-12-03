"""Terminal wave4/learned comparisons from identical genuine first-fuel arrivals."""
import argparse
from hashlib import sha256
import json
from shared import HERE,rows
from fit import read
from roll import ride,summary

def main(a):
    if a.summary:
        log=read(a.output)
        (HERE/a.output).with_suffix(".summary.json").write_text(json.dumps(dict(maps=len(log),configs=summary(log)),indent=2))
        return
    raw=read("goal-branches.jsonl");groups=[[],[],[]]
    for rec in raw:
        if not rec["branches"]:continue
        val={q["only_f_success"] for b in rec["branches"] for q in b["outcomes"].values()}
        group=0 if len(val)>1 else 1 if True in val else 2
        groups[group].append(rec)
    for group in groups:group.sort(key=lambda r:sha256(("warm-service"+r["geometry"]).encode()).digest())
    picked=[group[i] for i in range(max(map(len,groups))) for group in groups if i<len(group)][:a.n]
    maps={r["geometry"]:r for r in rows("large")[0]};out=HERE/a.output
    history=read(a.output) if out.exists() else [];done={r["geometry"] for r in history}
    with out.open("a",encoding="utf8") as stream:
        for rec in picked:
            if rec["geometry"] in done:continue
            pre=next(iter(rec["paths"].values()))[:rec["first"]]
            result=ride(maps[rec["geometry"]],None,a.configs,True,pre)
            result.update(bank="large",first_prefix="train-only shortest full-map trip to fuel",common_prefix=pre)
            stream.write(json.dumps(result,separators=(",",":"))+"\n");stream.flush();history.append(result)
            if len(history)%20==0:print("warm",len(history),{k:v["success"] for k,v in summary(history).items()},flush=True)
    out.with_suffix(".summary.json").write_text(json.dumps(dict(maps=len(history),configs=summary(history)),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("n",type=int);p.add_argument("output");p.add_argument("--configs",nargs="+",default=[])
    p.add_argument("--summary",action="store_true")
    main(p.parse_args())
