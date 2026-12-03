"""Label exit and service reachability separately after each legal physical movement."""
import argparse
import json

import numpy as np
import torch

from budget_risk import active, features, public
from clone_wave4 import HERE, MOVES, SOURCE, env_for
from fuel_walk_data import selected_states
from global_atlas import parent
from late_opportunities import advance
from maze.grid import destination, wave


def extra_states(i,row):
    if i>=600:
        return []
    result = {}
    rng = np.random.default_rng(29113123+i)
    record=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    env=env_for(row);pair=(None,None)
    for step,a in enumerate(bytes.fromhex(record["base"]["actions"])):
        v=env.view
        if active(v) and 0<v.fuel_distance<=65:
            key=(v.position,v.fuel,v.health,pair)
            if key not in result and sum(destination(v.window,(1,1),m) is not None for m in MOVES)>=2:
                result[key]=((step==record["first_irreversible"],rng.random()),v,pair)
        pair=advance(env,a)
    return [(v,p) for _,v,p in sorted(result.values(),key=lambda t:t[0],reverse=True)[:6]]


def collect(i,row):
    env=env_for(row)
    grid=env.level.grid
    goal=dict((p,d) for p,d,_ in wave(grid,[env.level.goal]))
    fields=env._lengths
    x=[];legal=[];target=[];own=[];seen=set()

    def add(v,pair,f,m,action):
        if (v,pair) in seen:return
        seen.add((v,pair));ys=[]
        for j,move in enumerate(MOVES):
            q=destination(grid,v.position,move)
            assert bool(m[j])==(q is not None)
            if q is None:q=v.position
            tile=grid[q[1]][q[0]]
            fleft=100 if m[j] and tile=="F" else v.fuel-1
            hleft=200 if m[j] and tile=="R" else 2*v.health-1
            # After an ordinary move the best remaining repair budget is 2h-1.
            # On arrival at R the new health is 100, with one of two possible phases.
            bf=goal[q]>fleft;br=goal[q]>hleft
            nf=fields["F"][q]>fleft;nr=fields["R"][q]>hleft
            dead=q!=env.level.goal and (fleft<=0 or bf and nf or br and nr)
            ys.append((dead,bf,nf,br,nr,fields["F"][q]<v.fuel_distance))
        x.append(f);legal.append(m);target.append(ys);own.append(action)

    name=f"{i:05}.npz"
    with np.load(HERE/"fuel-walk-data"/name) as a,np.load(HERE/"walk-grammar-data"/name) as b:
        assert str(a["geometry"])==str(b["geometry"])==row["geometry"]
        chosen=selected_states(i,row)
        assert len(chosen)==len(a["own"])
        original,gram,actions,down=a["features"],b["stats"],a["own"],a["down"]
        for j,(v,pair,directions) in enumerate(chosen):
            assert np.array_equal(directions,down[j])
            if active(v):
                f,m=features(v,pair,original[j],gram[j],int(actions[j]))
                add(v,pair,f,m,int(actions[j]))
    for v,pair in extra_states(i,row):
        if (v,pair) not in seen:
            f,m=public(v,pair)
            add(v,pair,f,m,int(parent().adjust(v,pair).argmax()))
    return dict(features=x,legal=legal,labels=np.asarray(target,bool),own=own,geometry=row["geometry"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("start",type=int);p.add_argument("end",type=int)
    args=p.parse_args();assert 0<=args.start<args.end<=2400
    torch.set_num_threads(1)
    raw=SOURCE.read_bytes().splitlines();out=HERE/"budget-risk-data";out.mkdir(exist_ok=True)
    for i in range(args.start,args.end):
        path=out/f"{i:05}.npz"
        if not path.exists():
            pack=collect(i,json.loads(raw[i]));tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**pack);tmp.replace(path)
        if (i+1-args.start)%100==0:print(i+1,flush=True)
