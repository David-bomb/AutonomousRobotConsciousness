"""Check every rejected counterfactual reading against real training-maze distance fields."""
import argparse
from collections import Counter
import json
import numpy as np

from clone_wave4 import HERE,MOVES,env_for
from descent_policy import evidence
from policy import ROOT
from maze.grid import wave, destination, locations
from runtime import late


def check(split,count):
    originals={r["geometry"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
    paths=sorted((HERE/"action-search/composed"/split).glob("*.7.json"))[:count]
    assert len(paths)==count
    stats=Counter()
    examples=[]
    for p in paths:
        log=json.loads(p.read_bytes())
        env=env_for(originals[log["geometry"]])
        grid=env.level.grid
        fields=[{q:d for q,d,_ in wave(grid,locations(grid,k))} for k in "FR"]
        pair=(None,None)
        opportunities=Counter()
        for a in bytes.fromhex(log["actions"]):
            v=env.view
            if late().decide(v,pair) is not None:break
            free=(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
            dest=[destination(grid,env.position,m) for m in MOVES]
            legal=np.array([q is not None for q in dest])
            if legal.sum()>1 and min(free)<=18:
                signs,nodes=evidence(v,pair)
                stats.update(states=1,nodes=nodes)
                for k,d in enumerate(fields):
                    down=[]
                    for i in np.flatnonzero(legal):
                        true=d[dest[i]]-d[v.position]
                        assert signs[i,k] & (1<<(1+true)),(log["geometry"],env.steps,i,k,true,int(signs[i,k]))
                        stats.update(checked=1,excluded=3-int(signs[i,k]).bit_count(),single=int(signs[i,k]).bit_count()==1)
                        if signs[i,k]&1:down.append(i)
                    if d[v.position]>0:assert down
                    if k==int(free[1]<free[0]) and a not in down and down:
                        opportunities["other_may_descend"]+=1
                        if len(down)==1:opportunities["unique_descent"]+=1
            pair=v.fuel_distance,v.repair_distance
            env.step(MOVES[a])
        stats["maps"]+=1
        if opportunities:examples.append(dict(geometry=log["geometry"],outcome=log["outcome"],evidence=dict(opportunities)))
        if stats["maps"]%20==0:print(dict(stats),flush=True)
    out=dict(split=split,stats=dict(stats),opportunities=examples,incorrect_rejections=0)
    (HERE/f"descent-audit-{split}.json").write_text(json.dumps(out,indent=2))
    print(dict(stats),len(examples),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["fit","pick"])
    p.add_argument("count",type=int)
    a=p.parse_args()
    check(a.split,a.count)
