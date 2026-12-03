"""Readable family-level geometry statistics and decision examples from the held records."""
import json
from common import RUNS,HERE,write
import numpy as np


def main():
    result=RUNS/"FR01PT"
    split=json.loads((RUNS/"FR01D/split.json").read_bytes())["held"]
    with np.load(result/"held-predictions.npz") as pack:
        p=pack["pred"];truth=pack["truth"];m=pack["map"];d=pack["delta_by_map"]
    orders=[json.loads(line) for line in (result/"held-orders.jsonl").read_bytes().splitlines()]
    fam={}
    for family in sorted({n.split("-")[-2] for n in split}):
        ids=[i for i,n in enumerate(split) if n.split("-")[-2]==family]
        mask=np.isin(m,ids)
        fam[family]=dict(maps=len(ids),groups=int(mask.sum()),cost_delta=float(d[ids].mean()),
                         brier_per_map=float(np.mean([np.mean((p[m==i,0]-truth[m==i,0])**2) for i in ids if (m==i).any()])) if mask.any() else None)
    if orders:
        tail=[min(orders,key=lambda r:r["delta"]),max(orders,key=lambda r:r["delta"])]
        for row in tail:
            row["name"]=split[row["map"]]
    else:
        tail=[]
    write(HERE/"evaluation/held-analysis.json",dict(family=fam,extremes=tail))


if __name__=="__main__":
    main()
