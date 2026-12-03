"""Preregister controllers, run complete real outings, then freeze before opening held evaluations."""
from collections import Counter
from functools import lru_cache
import json
import os
import sys
import time
import numpy as np
import torch
import station_policy as pol
from station_banks import HERE, RUN, SOURCE, rows, put, sha
from witness_data import level
from maze.environment import Environment, Status

PUBLISH=RUN/"witness/specific-stations"
# Both training arms learn the old first TYPE. Only specific learns generator station identities.
# Gating and rank sweeps are shared; some rows allow the period-two objective to change the first type.
GRID={
    "conservative":[3.4,.17,.25,14,.75,0],
    "free":[6.1,.075,.25,12,.90,0],
    "fuel":[7.8,.065,1.75,14,1.,0],
    "type-soft":[4.4,.13,.05,22,.65,3.4],
    "type-wide":[7.,.07,.05,24,.9,5.8],
    "type-direct":[11.,.045,0,90,1.,12.],
    "type-dominant":[22.,.025,0,120,1.1,20.],
    "type-safe":[3.1,.23,0,30,1.,8.],
    "type-lean":[8.,.075,.45,25,.45,6.5]}
CONFIG={family+"-"+key:[family,*p[:4],p[4] if family=="specific" else 0.,p[5]]
        for family in ("nearest","specific") for key,p in GRID.items()}

def register():
    put(HERE/"pick-design.json",dict(configurations=CONFIG,tiebreak=["max full successes","min losses vs wave9","min edited actions","insertion order"],
        physical_arms=["wave9","nearest","specific","matched-nearest","original-type","free-type"],
        controls={"matched-nearest":"same specific weights and chosen configuration except replace identity directions with nearest ones",
                "original-type":"same chosen specific package with original-type preference clamped to at least 20",
                "free-type":"same chosen specific package without original-type term"},
        files={k:sha(HERE/k) for k in ("station_policy.py","fit_stations.py","witness_data.py","station_banks.py","bank-registration.json","station_trials.py")}))

def journal(lvl,base,decide):
    e=Environment(lvl,health_period=2);pair=(None,None);first={};flips=[]
    acts=bytearray();post=0
    while e.status is Status.RUNNING:
        v=e.view;scores=decide(v,pair)
        assert scores.shape==(8,) and np.isfinite(scores).all()
        a=int(scores.argmax());old=pol.reference(v,pair)
        if first and not base:
            assert np.array_equal(scores,old)
            post+=1
        b=int(old.argmax())
        if a!=b:flips.append([e.steps,b,a,v.fuel,v.health,v.fuel_distance,v.repair_distance])
        pair=(v.fuel_distance,v.repair_distance);acts.append(a);e.step(pol.MOVES[a])
        x,y=e.position;c=lvl.grid[y][x]
        if e.moved and c in "FR":first.setdefault(c,dict(step=e.steps,fuel=e.fuel,health=e.health,position=[x,y]))
    return dict(outcome=e.status.name,steps=e.steps,terminal=[*e.position,e.fuel,e.health],refuels=e.refuels,repairs=e.repairs,
                first=first,actions=acts.hex(),changed=len(flips),first_changes=flips,post_score_equality=post)

def paired(old,new):
    a=old["outcome"]=="SUCCESS";b=new["outcome"]=="SUCCESS"
    return "gain" if b and not a else "loss" if a and not b else "both_success" if b else "both_failure"

def net(name):
    model=pol.Stations()
    model.load_state_dict(torch.load(HERE/(name+"-head.pt"),map_location="cpu",weights_only=True)["state"])
    return model.eval().requires_grad_(False)

def run(split):
    assert (HERE/"pick-design.json").is_file()
    if split=="pick":models={name:net(name) for name in ("nearest","specific")}
    else:
        frozen=json.loads((HERE/"freeze.json").read_bytes())
        assert frozen["policy_sha256"]==sha(HERE/"station_policy.py")
        blobs={}
        for k,params in frozen["physical_arms"].items():
            f=HERE/params["file"];assert sha(f)==params["sha256"];blobs[k]=f.read_bytes()
    dest=HERE/split;dest.mkdir(exist_ok=True);start=time.monotonic()
    for i,row in enumerate(rows(split),1):
        path=dest/(row["name"]+".json")
        if path.is_file():continue
        lvl=level(row);arms={"wave9":journal(lvl,True,pol.reference)}
        if split=="pick":
            scorers={k:lru_cache(2048)(lambda v,pair,model=mdl:pol.predict(model,v,pair)) for k,mdl in models.items()}
            for k,cfg in CONFIG.items():
                def evaluate(v,pair):return pol.adjust(v,pair,scorers[cfg[0]](v,pair),cfg) if pol.margin.previous.active(v) else pol.reference(v,pair)
                arms[k]=journal(lvl,False,evaluate)
            for s in scorers.values():s.cache_clear()
        else:
            for k,payload in blobs.items():
                ctrl=pol.load(payload)
                arms[k]=journal(lvl,False,lambda v,pair:ctrl.scores(v))
        put(path,dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],arms=arms))
        for f in (pol.features,pol.reference,pol.margin.observation,pol.margin.previous.inputs,pol.margin.previous.baseline):f.cache_clear()
        if i in (1,5) or i%20==0:print(split,i,round(time.monotonic()-start,1),flush=True)

def freeze():
    reg=json.loads((HERE/"pick-design.json").read_bytes())
    assert reg["configurations"]==CONFIG and all(sha(HERE/k)==h for k,h in reg["files"].items())
    rr=[json.loads((HERE/"pick"/(r["name"]+".json")).read_bytes()) for r in rows("pick")]
    assert len(rr)==100
    ranking={}
    for k in CONFIG:
        tags=Counter(paired(r["arms"]["wave9"],r["arms"][k]) for r in rr)
        ranking[k]=dict(wins=tags["both_success"]+tags["gain"],gained=tags["gain"],lost=tags["loss"],changes=sum(r["arms"][k]["changed"] for r in rr))
    def winner(family):
        return max((k for k,c in CONFIG.items() if c[0]==family),key=lambda k:(ranking[k]["wins"],-ranking[k]["lost"],-ranking[k]["changes"]))
    winners={k:winner(k) for k in ("nearest","specific")}
    specs={k:(k,CONFIG[w]) for k,w in winners.items()}
    cfg=CONFIG[winners["specific"]]
    specs["matched-nearest"]=("specific",["nearest",*cfg[1:5],0.,cfg[6]])
    specs["original-type"]=("specific",[*cfg[:6],max(20.,cfg[6])])
    specs["free-type"]=("specific",[*cfg[:6],0.])
    arms={}
    for k,(family,config) in specs.items():
        f=HERE/("frozen.pt" if k=="specific" else k+"-frozen.pt")
        package={"state":torch.load(HERE/(family+"-head.pt"),weights_only=True,map_location="cpu")["state"],"config":config}
        if not f.is_file():torch.save(package,f)
        assert pol.load(f.read_bytes()).cfg==config
        arms[k]=dict(file=f.name,sha256=sha(f),config=config,training_family=family)
    put(HERE/"freeze.json",dict(winners=winners,ranking=ranking,physical_arms=arms,policy_sha256=sha(HERE/"station_policy.py"),
        pick_plan_sha256=sha(HERE/"pick-design.json"),fit_report_sha256=sha(HERE/"training-report.json"),ancestor_seal_sha256=sha(pol.BASE/"seal.json")))
    rel=lambda p:os.path.relpath(p,PUBLISH).replace("\\","/")
    parent=json.loads((pol.BASE/"seal.json").read_bytes())
    for k,h in parent["files"].items():assert sha((pol.BASE/k).resolve())==h,k
    # Inherited training declarations stay exactly as published in the wave9 seal.
    # Only runtime files are reopened; central-development evaluation banks remain closed.
    files={rel((pol.BASE/k).resolve()):h for k,h in parent["files"].items()}
    for f in (pol.BASE/"seal.json",pol.MARG/"arrival_policy.py",pol.MARG/"margin_view.dll",pol.MARG/"margin_view.cpp"):files[rel(f)]=sha(f)
    files.update({k:sha(HERE/k) for k in ("station_policy.py","frozen.pt")})
    extra={rel((pol.BASE/k).resolve()):h for k,h in parent["extra_train"].items()}
    extra[rel(SOURCE)]=sha(SOURCE)
    put(HERE/"seal.json",dict(entry="station_policy",weights="frozen.pt",pythonpath=["."],files=files,extra_train=extra))
    print("sealed",winners,arms["specific"]["config"],sha(HERE/"seal.json"),flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    phases=sys.argv[1:]
    for phase in phases:
        if phase=="register":register()
        elif phase=="freeze":freeze()
        else:
            assert phase in ("pick","hold-1","hold-2")
            run(phase)
