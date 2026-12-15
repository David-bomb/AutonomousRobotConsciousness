"""Freeze an ordinary certification rule and retain its full map-by-map paired physical results."""
import argparse
from collections import Counter
import json
import sys
from prepare_wave3 import HERE,SURVEY,ROOT,DIP,digest,encode,put
from audit_fuel_gradient import Board,Trip
from pack_selection_runs import archive
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from joint_safe import decision
from global_atlas import parent
import torch
torch.set_num_threads(1)
OUT=HERE/"joint-safe-trials"
SOURCE=ROOT/"results/E-0016/sequence/spatial/large.jsonl"

def seal():
    OUT.mkdir(exist_ok=True)
    from joint_constraints import solver_library
    version=solver_library().get_version_string();assert version=="4.13.4"
    names=("joint-safe-plan.json","joint_safe_trials.py","survey/joint_safe.py","survey/joint_constraints.py",
           "survey/generator_bounds.py","survey/generator_query.py","survey/first_refuel.py","survey/mixed_worlds.py",
           "survey/mixed_worlds.dll","survey/paths.bin")
    put(OUT/"lock.json",encode(dict(sources={n:digest(HERE/n) for n in names},
        solver=version,training_bank=digest(SOURCE),baseline=digest(DIP/"wave9/seal.json"))))

def run(start,end):
    assert 0<=start<end<=200
    lock=json.loads((OUT/"lock.json").read_bytes())
    assert all(digest(HERE/n)==h for n,h in lock["sources"].items())
    rows=SOURCE.read_bytes().splitlines()
    for i in range(start,end):
        dest=OUT/f"{i:04}.json"
        if dest.exists():continue
        row=json.loads(rows[i]);b=Board(row);env=env_for(row);pair=None,None;log=bytearray();counts=Counter();changes=[]
        base=json.loads((SURVEY/"router-trips"/(row["name"]+".0.json")).read_bytes())
        raw=bytes.fromhex(base["actions"]);same=True
        while env.status==Status.RUNNING:
            v=env.view;own=int(parent().adjust(v,pair).argmax())
            if same:assert own==raw[len(log)]
            a,reason=decision(v,pair);counts[reason]+=1
            if a!=own:
                changes.append([len(log),own,a]);same=False
            env.step(MOVES[a]);log.append(a);pair=v.fuel_distance,v.repair_distance
        if same:assert bytes(log)==raw
        trip=Trip(b)
        for a in log:trip.step(a)
        before=Trip(b)
        for a in raw:before.step(a)
        assert before.status==base["outcome"] and trip.status==env.status.name
        assert (trip.n,trip.services["F"],trip.services["R"])==(env.steps,env.refuels,env.repairs)
        assert not changes or before.status!="SUCCESS"
        put(dest,encode(dict(index=i,geometry=row["geometry"],parent=before.status,outcome=trip.status,actions=log.hex(),
            parent_actions=raw.hex(),counts=counts,changes=changes,steps=trip.n)))
        if (i+1-start)%50==0:print(i+1,flush=True)

def summary():
    paths=sorted(OUT.glob("[0-9][0-9][0-9][0-9].json"));assert len(paths)==200
    g=Counter();reasons=Counter()
    for p in paths:
        r=json.loads(p.read_bytes());a=r["parent"]=="SUCCESS";b=r["outcome"]=="SUCCESS"
        g.update(maps=1,parent=int(a),candidate=int(b),gain=int(b and not a),loss=int(a and not b),
                 distinct_actions=r["steps"]+(len(bytes.fromhex(r["parent_actions"])) if r["changes"] else 0),
                 changed_maps=int(bool(r["changes"])))
        reasons.update(r["counts"])
    archive("joint-safe-training-trips",[OUT/"lock.json",*paths])
    put(OUT/"decision.json",encode(dict(counts=g,reasons=reasons,eligible=g["gain"]>0 and not g["loss"],
         freeze=digest(OUT/"lock.json"),archive=digest(HERE/"joint-safe-training-trips.zip"))))
    print(g,reasons,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("seal","run","summary"));p.add_argument("bounds",nargs="*",type=int)
    a=p.parse_args()
    if a.action=="seal":seal()
    elif a.action=="run":run(*a.bounds)
    else:summary()
