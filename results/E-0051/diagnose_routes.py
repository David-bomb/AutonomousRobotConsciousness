"""Descriptive calibration and address opportunities from stored PP02 inputs. No simulator or inference."""
import gzip
import json
from pathlib import Path
import pickle
from collections import Counter,defaultdict
import numpy as np
p=Path(__file__).resolve().parent/"runs"
decisions={(r["mode"],r["name"],r["step"]):r for ln in (p/"PP02-diagnostic.jsonl").read_bytes().splitlines() if (r:=json.loads(ln))}
with gzip.open(p/"PP02-diag.pkl.gz","rb") as f: panels=pickle.load(f)
out={}
for mode,samples in panels.items():
    counts=Counter();maps=defaultdict(list);bins=defaultdict(lambda:[0,0.,0.])
    for features,good,alive,addr,default,meta in samples:
        key=mode,meta["name"],meta["step"];actual=decisions[key]
        allowed=features[...,0]>.5
        pred=features[...,1][allowed];label=alive[allowed]
        maps[meta["name"]].append([pred.mean(),label.mean(),((pred-label)**2).mean()])
        for b in range(5):
            inbin=(pred>=b/5)&((pred<(b+1)/5) if b<4 else pred<=1.)
            bins[b][0]+=int(inbin.sum());bins[b][1]+=float(pred[inbin].sum());bins[b][2]+=float(label[inbin].sum())
        counts["snapshots"]+=1
        counts["any_plan_succeeds"]+=int(alive.any())
        if not alive.any():continue
        matched=addr==default
        needs_change=not alive[matched].any()
        counts["needs_different_address_to_survive"]+=int(needs_change)
        counts["shortest_needs_new_address"]+=int(not good[matched].any())
        if needs_change:
            counts["changed_when_essential"]+=int(actual["address"]!=default)
            counts["survived_when_change_essential"]+=int(actual["chosen_success"])
        counts["ties_between_first_addresses"]+=int(len(np.unique(addr[good.any(axis=1)]))>1)
    means=np.mean([np.mean(v,axis=0) for v in maps.values()],axis=0)
    out[mode]=dict(counts=dict(counts),map_balanced_mean_prediction=float(means[0]),
        map_balanced_true_rate=float(means[1]),map_balanced_brier=float(means[2]),constant_half_brier=.25,
        bins={k:dict(n=n,p=(a/n if n else None),truth=(b/n if n else None)) for k,(n,a,b) in bins.items()})
(p/"route-calibration.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(out["joint"]["counts"],out["joint"]["map_balanced_mean_prediction"],out["joint"]["map_balanced_true_rate"])
