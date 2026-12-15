"""Replay distinct first-action branches to the actual terminal with all further moves made by W9."""
import argparse
from collections import Counter
import json
import numpy as np
from landmark_probability_pilot import inputs,env_for,parent
from clone_wave4 import MOVES,Status
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,SURVEY,encode,put,digest


def choices(obs,own,legal):
    if not obs:return [own]*13
    x=np.array([z["likelihood"][12:] for z in obs]).sum(1);votes=np.array([z["gradient"] for z in obs])
    score=[np.average(votes,axis=0,weights=w) for w in (np.ones(len(x)),np.sqrt(x),x)]
    result=[own];legal=np.asarray(legal)
    for j in range(4):
        for margin in (.10,.35,.60):
            q=score[min(j,2)];best=int(np.where(legal,q,-2).argmax())
            change=q[best]-q[own]>=margin
            if j==3:change=change and best==int(np.where(legal,score[0],-2).argmax()) and score[0][best]-score[0][own]>=margin
            result.append(best if change else own)
    return result


def collect(i):
    directory=SURVEY/"landmark-first-trips";directory.mkdir(exist_ok=True);path=directory/f"{i:05}.json"
    if path.exists():return
    raw,_=inputs();row=json.loads(raw[i])
    d=json.loads((SURVEY/"landmark-weighted-reset"/f"{i:05}.json").read_bytes());assert d["geometry"]==row["geometry"]
    own=d["own"];options=choices(d["proposals"],own,d["legal"])
    logs={}
    for first in sorted(set(options)):
        env=env_for(row);v=env.view;pair=None,None;steps=bytearray()
        assert int(parent().adjust(v,pair).argmax())==own
        while env.status==Status.RUNNING:
            v=env.view;a=first if not steps else int(parent().adjust(v,pair).argmax())
            steps.append(a);pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
        logs[first]=dict(actions=steps.hex(),success=env.status==Status.SUCCESS,outcome=env.status.name,
                         repairs=env.repairs,refuels=env.refuels,steps=env.steps)
    put(path,encode(dict(index=i,geometry=d["geometry"],choices=options,routes=logs)))


def summarize():
    raw,_=inputs();scores=[Counter() for _ in range(13)];paths=[];nsteps=0
    for i in range(4000,4600):
        row=json.loads(raw[i]);p=SURVEY/"landmark-first-trips"/f"{i:05}.json";paths.append(p)
        r=json.loads(p.read_bytes());assert r["geometry"]==row["geometry"];b=Board(row)
        inputs_row=json.loads((SURVEY/"landmark-weighted-reset"/f"{i:05}.json").read_bytes())
        assert r["choices"]==choices(inputs_row["proposals"],inputs_row["own"],inputs_row["legal"])
        for act,trip in r["routes"].items():
            t=Trip(b);moves=bytes.fromhex(trip["actions"]);assert moves[0]==int(act)
            for a in moves:t.step(a)
            assert (t.status,t.n,t.services["F"],t.services["R"])==(trip["outcome"],trip["steps"],trip["refuels"],trip["repairs"])
            nsteps+=t.n
        root=r["choices"][0];base=r["routes"][str(root)]["success"]
        for config,act in enumerate(r["choices"]):
            win=r["routes"][str(act)]["success"]
            scores[config].update(success=int(win),rescued=int(win and not base),lost=int(base and not win),changes=int(act!=root))
    from pack_selection_runs import archive
    archive("landmark-first-trips",paths)
    out=dict(records=scores,physical_actions=nsteps,maps=len(paths),plan=digest(HERE/"landmark-trip-plan.json"),
             archive=digest(HERE/"landmark-first-trips.zip"),proceed=any(z["success"]>=scores[0]["success"]+4 for z in scores[1:]))
    put(SURVEY/"landmark-first-trips.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(collect,range(4000,4600),chunksize=4)):
            if j%200==199:print(j+1,flush=True)
    summarize()
