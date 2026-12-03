"""Диагностика M по записанным файлам, без среды."""
from pathlib import Path
import sys
import json
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat_dev import RESULTS,rows,paired,keyed,sha,save
import torch

here=Path(__file__).resolve().parent
r=here.parent/"runs"
new=keyed(rows(here/"M04/outcomes.jsonl"))
pairs={}
for stage in ("M00","M01a","M01b"):
    old=keyed(rows(r/stage/"initial.jsonl"))
    pairs[stage]=paired(old,new)
panel=rows(r/"M01b/paired-readings.jsonl")
assert len({(v['name'],v['step']) for v in panel})==len(panel)
metrics=dict(n=len(panel),maps=len({v['name'] for v in panel}),raw=mean(v['raw_error'] for v in panel),
             fit=mean(v['fit_error'] for v in panel),raw_exact=mean(v['raw_exact'] for v in panel),
             fit_exact=mean(v['fit_exact'] for v in panel),changed_votes=sum(v['votes_differ'] for v in panel))
load=lambda p:torch.load(p,map_location="cpu",weights_only=True)
a=load(r/"M01b/initial.pt")
b=load(r/"M03/frozen.pt")
i=load(RESULTS/"E-0020/itinerary/runs/I02/frozen.pt")
assert all(torch.equal(net["base."+k],v) for net in (a,b) for k,v in i.items())
deltas={k:float((v.double()-a[k].double()).abs().max()) for k,v in b.items()}
p=RESULTS/"E-0020/train-extra/train.jsonl"
assert sha(p)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
maps={x["name"] for x in rows(p)}
episodes=rows(r/"M02P/train.jsonl")+rows(r/"M02T/train.jsonl")
assert len(episodes)==96 and all(x['name'] in maps for x in episodes) and not maps.intersection(new)
sources=[r/stage/"initial.jsonl" for stage in ("M00","M01a","M01b")]+[r/"M01b/paired-readings.jsonl",r/"M01b/initial.pt",r/"M03/frozen.pt"]
summary=dict(pairs=pairs,matched_readings=metrics,max_abs_tensor_delta=deltas,train_episodes=len(episodes),
             unique_train=len({v['name'] for v in episodes}),sources={p.relative_to(RESULTS).as_posix():sha(p) for p in sources})
save(here/"M04/comparison.json",summary)
print([(k,v["n_before"],v["n_after"],v["gained"],v["lost"],v["changed"]) for k,v in pairs.items()],metrics,max(deltas.values()))

