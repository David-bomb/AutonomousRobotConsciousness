"""Measure the terminal value of a true fuel-direction sensor solely on training maps."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,MOVES,env_for
from maze.grid import destination
from grouped_search import clone
from global_atlas import parent
from late_opportunities import advance,Status
from fuel_gate import gate

OPTIONS=[(s,p) for p in (True,False) for s in (0,1,3)]


def collect(i,row):
    base=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
    env=env_for(row);todo=[(env,(None,None),bytearray(),list(range(7)))]
    changes=[[] for _ in range(7)];results={}
    while todo:
        env,pair,log,ids=todo.pop()
        while env.status==Status.RUNNING:
            v=env.view;q=parent().adjust(v,pair);own=int(q.argmax());branches={};next_a=None
            for k in ids:
                a=own
                if k and gate(v,*OPTIONS[k-1]):
                    if next_a is None:
                        field=env._lengths["F"]
                        descent=np.array([field.get(destination(env.level.grid,env.position,m),10000)<v.fuel_distance for m in MOVES])
                        assert descent.any()
                        next_a=int(np.where(descent,q,-np.inf).argmax())
                    a=next_a
                    if a!=own:changes[k].append([env.steps,own,a])
                branches.setdefault(a,[]).append(k)
            seq=list(branches.items())
            for a,others in seq[1:]:
                alt=clone(env);prev=advance(alt,a)
                path=log.copy();path.append(a);todo.append((alt,prev,path,others))
            a,ids=seq[0];log.append(a);pair=advance(env,a)
        for k in ids:
            results[k]=dict(actions=log.hex(),outcome=env.status.name,changes=changes[k],
                            refuels=env.refuels,repairs=env.repairs)
    assert results[0]["actions"]==base["actions"] and results[0]["outcome"]==base["outcome"]
    return dict(index=i,geometry=row["geometry"],options=OPTIONS,arms=results)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=600
    torch.set_num_threads(1);raw=SOURCE.read_bytes().splitlines();out=HERE/"fuel-gradient-trips";out.mkdir(exist_ok=True)
    for i in range(a.begin,a.end):
        path=out/f"{i:05}.json"
        if path.exists():continue
        r=collect(i,json.loads(raw[i]));tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(r,separators=(",",":")),encoding="utf8");tmp.replace(path)
        if (i+1-a.begin)%50==0:print(i+1,flush=True)
