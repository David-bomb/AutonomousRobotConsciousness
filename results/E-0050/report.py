"""Summarise the frozen dev panel and actual RL decisions without new rollouts."""
from collections import Counter
import json
from common import HERE,RUNS,write
import numpy as np


def lines(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def main():
    ev=HERE/"evaluation"
    sel=json.loads((ev/"selection.json").read_bytes()); winner=sel["winner"]
    pairs=json.loads((ev/"paired.json").read_bytes())
    summary={}
    for name,p in pairs.items():
        a,b=name.split("-")
        before={r["name"]:r for r in lines(RUNS/a/"outcomes.jsonl")}
        after={r["name"]:r for r in lines(RUNS/b/"outcomes.jsonl")}
        changes=[]
        for m in p["maps"]:
            if not m["change"]:
                continue
            n=m["name"]; x,y=before[n],after[n]
            changes.append(dict(name=n,delta=m["change"],first_diff=m["first_changed_command"],
                                before=[x["status"],x["steps"],x["unique_positions"],x["refuels"],x["repairs"]],
                                after=[y["status"],y["steps"],y["unique_positions"],y["refuels"],y["repairs"]],
                                first_own_intervention=(y["changed_moves"] or [None])[0]))
        summary[name]=dict(gain=p["gained"],loss=p["lost"],different=p["different"],flips=changes)
    train=lines(RUNS/"FR03PT/pairs.jsonl");updates=lines(RUNS/"FR03PT/updates.jsonl")
    drift=[]
    for r in train:
        a,b=r["baseline"],r["stochastic"]
        r1=a["success"]+.1*np.clip((a["d0"]-a["de"])/max(1,a["d0"]),-1,1)-.001*min(a["steps"],150)
        r2=b["success"]+.1*np.clip((b["d0"]-b["de"])/max(1,b["d0"]),-1,1)-.001*min(b["steps"],150)
        drift.append(abs(float(r2-r1)-r["advantage"]))
    training=dict(maps=len(train),unique_maps=len({r["name"] for r in train}),
                  gain=sum(r["stochastic"]["success"]>r["baseline"]["success"] for r in train),
                  loss=sum(r["stochastic"]["success"]<r["baseline"]["success"] for r in train),
                  decisions=sum(len(r["decisions"]) for r in train),
                  nonzero_adv=sum(abs(r["advantage"])>1e-12 for r in train),
                  measured_updates=sum(r["parameter_max"]>0 for r in updates),
                  max_probability_delta=max(r["probability_max"] for r in updates),
                  reward_reconstruction_max=max(drift))
    write(ev/"analysis.json",dict(winner=winner,comparisons=summary,training=training))
    print(json.dumps(dict(comparisons={n:[p["gain"],p["loss"],p["different"]] for n,p in summary.items()},
                          training=training)),flush=True)


if __name__=="__main__":
    main()
