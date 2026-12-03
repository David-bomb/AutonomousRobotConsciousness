"""Full physical comparison. Pick configurations never see the two fixed validation banks."""
import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
import os
import time
from pathlib import Path
import numpy as np
import arrival_policy as pol
from banks import HERE,DIP,FUEL,SEED,put,rows,sha
from maze.environment import Environment,Status
from maze.levels import Level
import torch

CONFIGS={
    "safe-narrow":[2.6,.22,.38,.22,.60,2],
    "safe-medium":[4.2,.13,.50,.18,.52,2],
    "safe-wide":[6.2,.08,.75,.12,.48,2],
    "safe-options":[4.4,.12,.48,.32,.48,3],
    "learned-narrow":[3.1,.20,.42,.16,.58,0],
    "learned-medium":[4.9,.13,.62,.16,.50,0],
    "soft-options":[4.8,.12,.64,.24,.50,1],
    "safe-dominant":[8.2,.06,.95,.12,.48,3],
    "calibrated-strict":[3.8,.23,.30,.16,.52,4],
    "calibrated-medium":[5.8,.14,.49,.22,.50,4],
    "calibrated-wide":[8.5,.07,.72,.16,.44,4],
    "calibrated-options":[6.0,.11,.54,.24,.46,5]}


def register_pick():
    files=("arrival_policy.py","margin_view.dll","margin-head.pt","action-head.pt","physical.py",
           "registration.json","calibration-register.json","delay-register.json")
    put(HERE/"pick-plan.json",dict(configurations=CONFIGS,files={n:sha(HERE/n) for n in files},
        priority=["max complete successes","min lost complete fuel-strict successes","min changed actions"],
        reference=sha(FUEL/"seal.json")))


def level(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))


def journal(lvl,which,decide):
    e=Environment(lvl,health_period=2);pair=(None,None);first={}
    acts=bytearray();changes=0;post=0;flips=[]
    while e.status is Status.RUNNING:
        v=e.view
        scores=decide(v,pair)
        assert np.isfinite(scores).all() and scores.shape==(8,)
        a=int(scores.argmax())
        if which not in ("wave4","fuel-strict"):
            old=pol.reference(v,pair)
            if first:
                assert np.array_equal(scores,old)
                post+=1
            b=int(old.argmax())
            if a!=b:
                changes+=1
                flips.append([e.steps,b,a,e.fuel,e.health,v.fuel_distance,v.repair_distance])
        pair=(v.fuel_distance,v.repair_distance);acts.append(a)
        e.step(pol.MOVES[a])
        x,y=e.position;c=lvl.grid[y][x]
        if e.moved and c in "FR":
            first.setdefault(c,dict(step=e.steps,fuel=e.fuel,health=e.health,position=[x,y]))
    return dict(outcome=e.status.name,steps=e.steps,terminal=[*e.position,e.fuel,e.health],
                refuels=e.refuels,repairs=e.repairs,first=first,actions=acts.hex(),changed=changes,
                first_changes=flips,post_score_equality=post)


def run(split):
    if split=="pick":
        register_pick()
        pack=torch.load(HERE/"margin-head.pt",map_location="cpu",weights_only=True)
        net=pol.MarginNet();net.load_state_dict(pack["state"]);net.eval().requires_grad_(False)
        correction=torch.load(HERE/"action-head.pt",map_location="cpu",weights_only=True)
        cal=pol.ActionNet();cal.load_state_dict(correction["state"]);cal.eval().requires_grad_(False)
        configs=CONFIGS
    else:
        seal=json.loads((HERE/"freeze.json").read_bytes())
        assert sha(HERE/"arrival_policy.py")==seal["policy_sha256"] and sha(HERE/"frozen.pt")==seal["weight_sha256"]
        assert sha(HERE/"margin_view.dll")==seal["view_sha256"]
        for code,h in seal["reference_files"].items():assert sha(FUEL/code)==h
        frozen=(HERE/"frozen.pt").read_bytes()
        configs={seal["winner"]:seal["configuration"]}
    destination=HERE/split;destination.mkdir(exist_ok=True)
    reg=json.loads((HERE/"registration.json").read_bytes())
    initial=time.monotonic()
    maps=rows(split)
    assert [r["geometry"] for r in maps]==[r["geometry"] for r in reg["splits"][split]["maps"]]
    for i,row in enumerate(maps,1):
        target=destination/(row["name"]+".json")
        if target.is_file():continue
        lvl=level(row)
        records={"wave4":journal(lvl,"wave4",pol.previous.baseline),"fuel-strict":journal(lvl,"fuel-strict",pol.reference)}
        if split=="pick":
            estimates=lru_cache(4096)(lambda v,pair:pol.predictions(net,v,pair,cal))
            for name,params in configs.items():
                def score(v,pair):
                    return pol.adjust(v,pair,estimates(v,pair),params) if pol.previous.active(v) else pol.reference(v,pair)
                records[name]=journal(lvl,name,score)
            estimates.cache_clear()
        else:
            for name in configs:
                ctrl=pol.load(frozen)
                records[name]=journal(lvl,name,lambda v,pair:ctrl.scores(v))
        put(target,dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],arms=records))
        pol.previous.inputs.cache_clear();pol.previous.baseline.cache_clear();pol.reference.cache_clear()
        pol.observation.cache_clear()
        if i%20==0 or i==1:print(split,i,round(time.monotonic()-initial,1),flush=True)


def freeze():
    records=[json.loads(p.read_bytes()) for p in (HERE/"pick").glob("*.json")]
    assert len(records)==100
    ranking={}
    for name,params in CONFIGS.items():
        first=[r["arms"]["fuel-strict"]["outcome"]=="SUCCESS" for r in records]
        second=[r["arms"][name]["outcome"]=="SUCCESS" for r in records]
        ranking[name]=dict(wins=sum(second),lost=sum(a and not b for a,b in zip(first,second)),
                    gained=sum(b and not a for a,b in zip(first,second)),
                    changes=sum(r["arms"][name]["changed"] for r in records))
    best=max(CONFIGS,key=lambda k:(ranking[k]["wins"],-ranking[k]["lost"],-ranking[k]["changes"]))
    pack=torch.load(HERE/"margin-head.pt",weights_only=True,map_location="cpu")
    weights=dict(state=pack["state"],config=CONFIGS[best])
    if CONFIGS[best][-1]>=4:
        weights["cal_state"]=torch.load(HERE/"action-head.pt",weights_only=True,map_location="cpu")["state"]
    if not (HERE/"frozen.pt").is_file():torch.save(weights,HERE/"frozen.pt")
    ctrl=pol.load((HERE/"frozen.pt").read_bytes())
    assert ctrl.config==CONFIGS[best] and all(torch.equal(v,ctrl.net.state_dict()[k]) for k,v in pack["state"].items())
    put(HERE/"freeze.json",dict(winner=best,configuration=CONFIGS[best],ranking=ranking,weight_sha256=sha(HERE/"frozen.pt"),
                policy_sha256=sha(HERE/"arrival_policy.py"),view_sha256=sha(HERE/"margin_view.dll"),registered=sha(HERE/"registration.json"),
                pick_plan_sha256=sha(HERE/"pick-plan.json"),
                reference_files={k:sha(FUEL/k) for k in ("first_policy.py","frozen.pt","seal.json")}))
    pub=DIP/"results/RL90-2steps/margins/arrival-margin"
    rel=lambda path:os.path.relpath(path,pub).replace("\\","/")
    parent=json.loads((FUEL/"seal.json").read_bytes())
    for name,digest in (parent["files"]|parent["extra_train"]).items():
        assert sha((FUEL/name).resolve())==digest,name
    deps={rel((FUEL/k).resolve()):v for k,v in parent["files"].items()}
    deps.update({k:sha(HERE/k) for k in ("arrival_policy.py","frozen.pt","margin_view.cpp","margin_view.dll")})
    deps[rel(FUEL/"seal.json")]=sha(FUEL/"seal.json")
    put(HERE/"seal.json",dict(entry="arrival_policy",weights="frozen.pt",pythonpath=["."],files=deps,
        extra_train={rel((FUEL/k).resolve()):v for k,v in parent["extra_train"].items()}))
    print("frozen",best,ranking[best],sha(HERE/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("all","pick","hold-1","hold-2"))
    phase=p.parse_args().phase
    torch.set_num_threads(1)
    for split in ("pick","hold-1","hold-2"):
        if phase in (split,"all"):
            run(split)
            if split=="pick":freeze()
