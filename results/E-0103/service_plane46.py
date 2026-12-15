"""Сопоставить две поправки к локальному решению на одном предке 46."""
from collections import Counter
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_merge44 as merge
from service_window_training import ONLINE,TARGET,state
import service_window_training as window
from service_entry46 import SOURCE
from verify_series import evaluate
from frontier_data import FOLDER

OUT=HERE/"plane46"
PARENTS={"leader":SOURCE,"public":HERE/"runs/grpo-g4-memory46-public-32-s95002-elite-transfer/1024",
         "margin":HERE/"runs/grpo-g4-preserve46-strong-32-s95002-elite-transfer/1024"}
COLUMNS=list(range(512,544))
DESIGN={f"plane46-{i}-{j}":{"leader":1-(i+j)/4,"public":i/4,"margin":j/4}
        for i in range(5) for j in range(5)}
DIRECT=["plane46-0-0","plane46-4-0","plane46-0-4"]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()},
        design=DESIGN,direct=DIRECT,code={f:digest(HERE/f) for f in
             ("service_merge44.py","service_memory46_training.py","service_preserve46.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,columns=COLUMNS,
        design_rule="From online 46 add two learned weight differences from phases 112 and 114 on same source with multipliers independently drawn from 0,.25,.5,.75,1. Verify native control equivalence and exact support in last 115 columns of head input. Single frozen network, no inference switching. Direct controls and best non-control by dev/stage/lower bumps and held/native40,d32,d16 per direction and joint. Fresh GRPO restricted to CNN features at agent. Repeat winner and direct 46 if improving on 46. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,f in PARENTS.items():
        s=read(f/"summary.json")
        assert s["dev"]==dict(leader=46,public=46,margin=45)[k]
        assert evaluate(f,s,ids,stages)==digest(f/"weights.pt")==read(f/"dev-native-cpu-replay.json")["weights"]
    src={k:state(v) for k,v in PARENTS.items()}
    assert len(DESIGN)==25
    diff={}
    for tag,mix in DESIGN.items():
        net=merge.synthesize(src,mix)
        assert sum(mix.values())==1.
        with patch.object(window,"COLUMNS",list(range(512,627))):
            diff[tag]=window.diff(src["leader"],net)
        if tag in DIRECT:
            k=list(PARENTS)[DIRECT.index(tag)]
            assert all(torch.equal(v,src[k][n]) for n,v in net.items())
    assert sum(x==0 for x in diff.values())==1
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=diff))
    print(len(diff),digest(OUT/"registration.json"),flush=True)

def nominate():
    merge.nominate()
    points=read(OUT/"nominations.json")["points"]
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for tag,p in points.items():
        f=OUT/"candidates"/tag
        assert p["weights"]==evaluate(f,read(f/"summary.json"),ids,stages)
    picks=DIRECT.copy()
    for base,direct in zip(PARENTS,DIRECT,strict=True):
        assert read(OUT/"candidates"/direct/"dev/rides.json")==read(PARENTS[base]/"dev/rides.json")
    for a,b in [(True,False),(False,True),(True,True)]:
        options=[k for k in points if k not in DIRECT and bool(DESIGN[k]["public"])==a and bool(DESIGN[k]["margin"])==b]
        winner=max(options,key=lambda k:(points[k]["dev"],points[k]["stage"],-points[k]["bumps"]))
        held=max(options,key=lambda k:tuple(points[k][i] for i in ("native","d32","d16")))
        picks.extend([winner,held])
    course.register(OUT/"per-parent.json",dict(nominations=digest(OUT/"nominations.json"),picks=list(dict.fromkeys(picks))))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"orbit46fit/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(merge,"OUT",OUT),patch.object(merge,"DESIGN",DESIGN),patch.object(merge,"SOURCES44",PARENTS),patch.object(window,"COLUMNS",COLUMNS):
        if not (OUT/"per-parent.json").exists():nominate()
        picks=read(OUT/"per-parent.json")["picks"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for k in picks:
                results.append(merge.online(k,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            key=best["source"]
            direct=DIRECT[0]
            for b in ONLINE:
                for k in dict.fromkeys((direct,key)):
                    repeat.append(merge.online(k,b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
