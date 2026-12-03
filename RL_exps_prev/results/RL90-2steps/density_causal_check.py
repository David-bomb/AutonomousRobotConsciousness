"""Measure which matched-world scores predict genuine paired rescues or lost finishes."""
import argparse
from functools import lru_cache
import json
import sys
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from layout_weights import votes


@lru_cache(1)
def source():
    import torch
    torch.set_num_threads(1)
    return (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()


def collect(i):
    directory=SURVEY/"density-causal";directory.mkdir(exist_ok=True)
    dest=directory/f"{i:05}.json"
    if dest.exists():return
    d=json.loads((SURVEY/"capacity-causal-data"/f"{i:05}.json").read_bytes());saved=[]
    if d["branches"]:
        row=json.loads(source()[i]);base=json.loads((SURVEY/"router-trips"/(row["name"]+".0.json")).read_bytes())
        targets={r["step"]:r for r in d["branches"]};moves=bytes.fromhex(base["actions"])
        env=env_for(row);pair=None,None
        for t,a in enumerate(moves):
            v=env.view
            if t in targets:
                b=targets[t];assert a==b["own"]
                score,n=votes(v,pair);alt=b["action"]
                saved.append(dict(t=t,own=a,action=alt,n=n,margin=(score[:,alt]-score[:,a]).tolist(),
                                  terminal=int(b["outcome"]=="SUCCESS")-int(base["outcome"]=="SUCCESS"),truth=b["truth"]))
                if t==max(targets):break
            pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
    put(dest,encode(dict(index=i,geometry=d["geometry"],events=saved)))


def summarize():
    rows=[];files=[]
    for i in range(1600):
        path=SURVEY/"density-causal"/f"{i:05}.json";files.append(path)
        rows.extend((i,r) for r in json.loads(path.read_bytes())["events"])
    outcome=np.array([r["terminal"] for i,r in rows]);margin=np.array([r["margin"] for i,r in rows])
    n=np.array([r["n"] for i,r in rows]);metrics={}
    for group,include in (("all",np.ones(len(rows),bool)),("every_seventh",np.array([i%7==0 for i,r in rows]))):
        data={}
        for j,method in enumerate(("uniform","shape","shape_dfs")):
            v=margin[:,j];win=v[include & (outcome>0)];loss=v[include & (outcome<0)]
            auc=float((np.greater.outer(win,loss)+.5*np.equal.outer(win,loss)).mean());thresholds={}
            for m in (.15,.35,.60):
                go=include & (n>=2) & (v>=m)
                thresholds[str(m)]=dict(accepted=int(go.sum()),rescued=int((go&(outcome>0)).sum()),lost=int((go&(outcome<0)).sum()))
            data[method]=dict(auc=auc,thresholds=thresholds,changes_from_uniform=int((include & (abs(v-margin[:,0])>1.e-7)).sum()))
        metrics[group]=data
    from pack_selection_runs import archive
    archive("density-causal-estimates",files)
    put(SURVEY/"density-causal-audit.json",encode(dict(geometries=1600,branches=len(rows),outcomes=[int((outcome==v).sum()) for v in (-1,0,1)],
        metrics=metrics,weights=digest(SURVEY/"density-ratios.npz"),source=digest(HERE/"capacity-causal-training-trips.zip"),
        archive=digest(HERE/"density-causal-estimates.zip"))))
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(collect,range(1600),chunksize=6)):
            if j%400==399:print(j+1,flush=True)
    summarize()
