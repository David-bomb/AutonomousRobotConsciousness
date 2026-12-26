"""Measure terminal outcomes for four fixed early/late combinations on fresh training maps."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from path_model import PathHead
from policy import HERE,ROOT,MOVES
from maze.environment import Environment,Status
from maze.levels import Level
from search import load_departure
from release_phase import load as load_phase

@lru_cache(2)
def model(early):return PathHead(HERE/("path-head.pt" if early else "path-pilot.pt"))
@lru_cache(2)
def departure(mode):return load_phase() if mode else load_departure()
@lru_cache(4096)
def late_action(v,mode):
    q=departure(mode).decide(v)
    return None if q is None else int(q.argmax())
@lru_cache(8192)
def early_action(v,pair,early):
    mask,own,viable,expert,grad=model(early).estimate(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance]);stocks=np.array([v.fuel,2*v.health-1])
    priority=-(stocks-d)/5+.8*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3);priority[d==0]=-100
    mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
    q=.8*(grad@mix)+.7*viable+.3*np.exp((expert-expert[mask].max()).clip(-20,0));q[own]+=.52
    return int(np.where(mask,q,-1.e6).argmax())

def evaluate(row):
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    results=[]
    for early,late in [(0,0),(0,1),(1,0),(1,1)]:
        env=Environment(level,health_period=2);pair=(None,None);actions=[];transfer=None
        while env.status==Status.RUNNING:
            v=env.view;a=late_action(v,late)
            if a is None:a=early_action(v,pair,early)
            elif transfer is None:transfer=env.steps
            actions.append(a);pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
        results.append(dict(early=early,late=late,outcome=env.status.name,steps=env.steps,actions=bytes(actions).hex(),
                            transfer=transfer,refuels=env.refuels,repairs=env.repairs))
    return dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],family=row["family"],results=results)

def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=int,default=9500);p.add_argument("--count",type=int,default=300)
    a=p.parse_args();assert a.start>=9400
    source=ROOT/"results/E-0016/sequence/spatial/large.jsonl";raw=source.read_bytes().splitlines()
    bank=[json.loads(s) for s in raw[a.start:a.start+a.count]];assert len(bank)==a.count
    out=HERE/"option-data"/f"{a.start}-{a.count}";out.mkdir(exist_ok=True,parents=True)
    manifest=dict(source_sha256=sha256(source.read_bytes()).hexdigest(),start=a.start,
                  rows=[r["geometry"] for r in bank],options=["pilot-v2","pilot-phase","head-v2","head-phase"])
    meta=out/"registration.json"
    if meta.exists():assert json.loads(meta.read_bytes())==manifest
    else:meta.write_text(json.dumps(manifest,indent=2),encoding="utf8")
    wins=Counter();anywin=0
    for i,r in enumerate(bank):
        f=out/(r["name"]+".json")
        if not f.exists():
            result=evaluate(r);tmp=f.with_suffix(".partial");tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8");tmp.replace(f)
        result=json.loads(f.read_bytes())
        yes=[j for j,entry in enumerate(result["results"]) if entry["outcome"]=="SUCCESS"];anywin+=bool(yes);wins.update(yes)
        if (i+1)%25==0:print(i+1,dict(wins),anywin,flush=True)
    (out/"summary.json").write_text(json.dumps(dict(count=len(bank),wins=dict(wins),oracle_union=anywin),indent=2),encoding="utf8")

if __name__=="__main__":main()
