"""Independently replay the primary H24, baseline and matched immediate ablation, without opening further banks."""
from collections import Counter
import json
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,encode,put,digest
from replicate_belief import LOCAL,verify,PLAN


def main():
    verify();groups={};total=Counter();arm_names=("wave9","H24","immediate-same-threshold")
    sources={}
    for block in ("pick","first","second"):
        path=LOCAL/(block+"-maps.jsonl");sources[path.name]=digest(path);rows=list(map(json.loads,path.read_bytes().splitlines()))
        metrics=Counter();assert len(rows)==len({r["geometry"] for r in rows})==100
        for i,row in enumerate(rows):
            b=Board(row);stored={};won=[]
            for tag in (("cold",) if block=="pick" else ("cold","equal")):
                r=json.loads((LOCAL/(tag+"-"+block)/f"{i:03}.json").read_bytes());assert r["geometry"]==row["geometry"]
                stored.update(r["arms"])
            seen={}
            for arm in (arm_names[:2] if block=="pick" else arm_names):
                log=stored[arm];key=log["actions"]
                if key not in seen:
                    t=Trip(b)
                    for a in bytes.fromhex(key):t.step(a)
                    seen[key]=t;metrics["distinct_actions"]+=t.n
                t=seen[key];assert t.n==log["steps"] and t.status==log["status"]
                win=int(t.status=="SUCCESS");won.append(win);metrics[arm]+=win
            assert stored["H1"]["actions"]==stored["wave9"]["actions"]
            metrics.update(primary_rescued=int(won[1]>won[0]),primary_lost=int(won[1]<won[0]),maps=1)
        groups[block]=dict(metrics)
        if block!="pick":total.update(metrics)
    delta=[groups[k]["H24"]-groups[k]["wave9"] for k in ("first","second")]
    gate=sum(delta)>=4 and min(delta)>=0
    put(HERE/"belief-rollout-gate.json",encode(dict(blocks=groups,cold=total,delta=delta,qualified=gate,
        sources=sources,seal=digest(LOCAL/"seal.json"),plan=digest(PLAN),physics=digest(HERE/"verify-wave4/review.py"),
        comparison="H1 uses the same 0.5 marginal threshold as H24. The separate H1 threshold selected on training abstains and reproduces W9 exactly.")))
    print(groups,gate,flush=True)


if __name__=="__main__":main()
