"""An independent ordinary stock-physics outing from A for every map and controller."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import os
import sys
import time
import numpy as np
import torch
import contact_policy as pol
from contact_banks import HERE,RUN,sha,put,rows
from contact_data import level
from maze.environment import Environment,Status
PUBLISH=RUN/"contact/contact-values"
# Each family is selected on its single fresh pick hundred. No closed outcomes enter this operation.
CONTACT={
 "balance-safe":["balance",6.5,.16,1.3,1.2],"balance-mid":["balance",9.5,.09,.9,1.],
 "balance-open":["balance",15.,.045,.45,.8],"rank-safe":["rank",6.,.16,1.2,1.15],
 "rank-mid":["rank",12,.08,.75,1.],"viable-safe":["viable",8.,.115,1.,1.1],
 "viable-open":["viable",14.,.065,.55,.85],"stock-safe":["stock",7.5,.145,1.2,1.1],
 "stock-open":["stock",13.,.075,.6,.85]}
GRAD={"gradient-safe":["gradient",3.8,.23,0,1.2],"gradient-mid":["gradient",7.,.16,0,1.],
      "gradient-open":["gradient",12.,.09,0,.85]}
ALL={**CONTACT,**GRAD}

def register():
    put(HERE/"pick-plan.json",dict(configurations=ALL,primary_eligible=list(CONTACT),gradient_eligible=list(GRAD),
        tie_break=["max full successes","min wave9 successes lost","min locally changed decisions","declared order"],
        controls=["wave9","older-nearest","contact","gradient","type-only","time-only","sparse-terminal"],
        controls_rule="type-only, time-only, sparse-terminal are single output substitutions with all selected contact gating and strength parameters fixed.",
        files={n:sha(HERE/n) for n in ("contact_policy.py","contact_data.py","fit_contact.py","contact_trials.py","contact_banks.py","bank-registration.json","exclusion-audit.json")}))

def heads():
    receipt=json.loads((HERE/"fit-report.json").read_bytes());models={}
    for label,record in receipt["families"].items():
        p=HERE/record["filename"];assert sha(p)==record["sha256"]
        pkg=torch.load(p,weights_only=True,map_location="cpu");mdl=pol.ContactNet(pkg["width"]);mdl.load_state_dict(pkg["state"])
        models.setdefault(record["family"],[]).append(mdl.eval().requires_grad_(False))
    return models

def journey(lvl,decide):
    e=Environment(lvl,health_period=2);pair=(None,None);contacts={};actions=bytearray();changes=[];after=0
    while e.status is Status.RUNNING:
        v=e.view;original=pol.reference(v,pair);scores=decide(v,pair)
        assert scores.shape==(8,) and np.isfinite(scores).all()
        if contacts:
            assert np.array_equal(original,scores);after+=1
        own=int(original.argmax());a=int(scores.argmax());actions.append(a)
        if a!=own:changes.append([e.steps,own,a,v.fuel,v.health,v.fuel_distance,v.repair_distance])
        pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[a]);x,y=e.position;kind=lvl.grid[y][x]
        if e.moved and kind in "FR" and kind not in contacts:
            contacts[kind]=dict(step=e.steps,position=[x,y],fuel=e.fuel,health=e.health)
    return dict(actions=actions.hex(),steps=e.steps,outcome=e.status.name,terminal=[*e.position,e.fuel,e.health],
                refuels=e.refuels,repairs=e.repairs,first=contacts,first_changes=changes,post_score_equality=after)

def run(split):
    dest=HERE/split;dest.mkdir(exist_ok=True);start=time.monotonic()
    if split=="pick":models=heads()
    else:
        frozen=json.loads((HERE/"freeze.json").read_bytes());assert frozen["policy_sha256"]==sha(HERE/"contact_policy.py")
        payload={k:(HERE/rec["file"]).read_bytes() for k,rec in frozen["arms"].items()}
        for k,rec in frozen["arms"].items():assert sha(HERE/rec["file"])==rec["sha256"]
    older=(pol.WIT/"nearest-frozen.pt").read_bytes()
    for i,row in enumerate(rows(split),1):
        file=dest/(row["name"]+".json")
        if file.is_file():continue
        old=pol.ancestor.load(older);callbacks={"wave9":pol.reference,"older-nearest":lambda v,p:old.scores(v)}
        if split=="pick":
            calc={k:lru_cache(4096)(lambda v,p,net=g:pol.forward(net,v,p)) for k,g in models.items()}
            for k,cfg in ALL.items():
                family="gradient" if k in GRAD else "contact"
                def decide(v,p,cfg=cfg,family=family):
                    return pol.adjust(v,p,calc[family](v,p),cfg) if pol.ancestor.margin.previous.active(v) else pol.reference(v,p)
                callbacks[k]=decide
        else:
            for k,p in payload.items():
                ctrl=pol.load(p)
                callbacks[k]=lambda v,p,ctrl=ctrl:ctrl.scores(v)
        lvl=level(row);outs={k:journey(lvl,fn) for k,fn in callbacks.items()}
        put(file,dict(name=row["name"],tier=row["tier"],geometry=row["geometry"],arms=outs,
                      physical_actions=sum(t["steps"] for t in outs.values())))
        if split=="pick":
            for c in calc.values():c.cache_clear()
        for f in (pol.public,pol.ancestor.features,pol.ancestor.reference,pol.ancestor.margin.observation,pol.ancestor.margin.previous.baseline,pol.ancestor.margin.previous.inputs):f.cache_clear()
        if i in (1,5) or i%20==0:print(split,i,round(time.monotonic()-start,1),flush=True)

def freeze():
    plan=json.loads((HERE/"pick-plan.json").read_bytes());assert all(sha(HERE/k)==h for k,h in plan["files"].items())
    rr=[json.loads((HERE/"pick"/(r["name"]+".json")).read_bytes()) for r in rows("pick")];assert len(rr)==100
    ranking={}
    for k in rr[0]["arms"]:
        base=[r["arms"]["wave9"]["outcome"]=="SUCCESS" for r in rr];cur=[r["arms"][k]["outcome"]=="SUCCESS" for r in rr]
        ranking[k]=dict(wins=sum(cur),gained=sum(b and not a for a,b in zip(base,cur)),lost=sum(a and not b for a,b in zip(base,cur)),
                        changes=sum(len(r["arms"][k]["first_changes"]) for r in rr))
    def best(items):return max(items,key=lambda k:(ranking[k]["wins"],-ranking[k]["lost"],-ranking[k]["changes"]))
    winners={"contact":best(CONTACT),"gradient":best(GRAD)}
    config=CONTACT[winners["contact"]];families=heads();arms={}
    for label,family,cfg in [("contact","contact",config),("gradient","gradient",GRAD[winners["gradient"]]),
         ("type-only","contact",["type",*config[1:]]),("time-only","contact",["time",*config[1:]]),
         ("sparse-terminal","contact",["terminal",*config[1:]])]:
        f=HERE/("frozen.pt" if label=="contact" else label+"-frozen.pt")
        pack=dict(states=[n.state_dict() for n in families[family]],width=families[family][0].width,config=cfg)
        if not f.exists():torch.save(pack,f)
        test=pol.load(f.read_bytes());assert test.config==cfg
        assert all(torch.equal(x,t.state_dict()[k]) for net,t in zip(families[family],test.models) for k,x in net.state_dict().items())
        arms[label]=dict(file=f.name,sha256=sha(f),config=cfg)
    put(HERE/"freeze.json",dict(winners=winners,arms=arms,ranking=ranking,policy_sha256=sha(HERE/"contact_policy.py"),
        plan=sha(HERE/"pick-plan.json"),fit=sha(HERE/"fit-report.json"),parent=sha(pol.WIT/"seal.json")))
    rel=lambda p:os.path.relpath(p,PUBLISH).replace("\\","/")
    parent=json.loads((pol.WIT/"seal.json").read_bytes())
    files={rel((pol.WIT/k).resolve()):h for k,h in parent["files"].items()}
    assert all(sha((pol.WIT/k).resolve())==h for k,h in parent["files"].items())
    files.update({rel(pol.WIT/"seal.json"):sha(pol.WIT/"seal.json"),"contact_policy.py":sha(HERE/"contact_policy.py"),"frozen.pt":sha(HERE/"frozen.pt")})
    put(HERE/"seal.json",dict(entry="contact_policy",weights="frozen.pt",pythonpath=["."],files=files,
                              extra_train={rel((pol.WIT/k).resolve()):h for k,h in parent["extra_train"].items()}))
    print("frozen",winners,{f:ranking[w] for f,w in winners.items()},sha(HERE/"seal.json"),flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    for phase in sys.argv[1:]:
        if phase=="register":register()
        elif phase=="freeze":freeze()
        else:run(phase)
