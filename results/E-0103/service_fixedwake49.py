"""Проверка отбора фазы 190 на двух заранее заданных длинах подготовки."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
import measure
from protocol import HERE,course,digest,read,SEED
from own_grpo_transfer import transfer,WIDTH,BANK
from service_radial47 import TARGET,ONLINE
import service_wakecredit48 as source
import service_window_training as window
from frontier_data import FOLDER

OUT=HERE/"fixedwake49"
PREVIOUS="selectdose49"
ROOT=source.OUT
SEEDS=(SEED,SEED+1)
STEPS=(16,64)
KEYS=tuple((a,b)for b in STEPS for a in source.ARMS if a.endswith("rescue"))
COLS=source.ONLINE_COLS


def table():
    info=read(ROOT/"nominations.json")
    points={(p["arm"],p["step"]):p for p in info["points"] if (p["arm"],p["step"])in KEYS}
    reuse={(p["arm"],p["step"]):k for k,p in info["nominees"].items() if (p["arm"],p["step"])in KEYS}
    assert len(KEYS)==len(points)==12 and len(reuse)==5
    return points,reuse


def folder(tag,seed,b):
    return HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)


def register():
    points,reuse=table()
    spec=dict(driver=digest(Path(__file__)),device="cuda",seeds=SEEDS,steps=STEPS,online=ONLINE,keys=KEYS,
        code={f:digest(HERE/f)for f in ("service_wakecredit48.py","service_head_training.py",
             "service_window_training.py","own_grpo_transfer.py","retry_course.py","measure.py","night.py",
             "objectives.py","pooled_groups.py")},
        earlier=digest(ROOT/"complete.json"),preparation=digest(ROOT/"nominations.json"),
        registration=digest(ROOT/"registration.json"),train=digest(FOLDER/"train.json"),
        pools=digest(HERE/"train-pools.json"),selection=digest(BANK/"decisions/uniform-diagnostic.json"),
        weights={f"{k}-{n}":q["weights"]for (k,n),q in points.items()},
        reuse={f"{k}-{n}":label for (k,n),label in reuse.items()},columns=COLS,G=4,T=.25,
        starts=WIDTH,epochs=2,lr=.000025,design="Complete the two by three by two comparison of 190 rescue "
        "preparations without selection by probe or dev. Tied or separate previous-command offsets. "
        "Prior, own or equal joint train tapes. Fixed 16 or 64 preparation updates. Same pooled GRPO "
        "continuation as 190 on both seeds. Reuse five existing first-seed controls, record them separately "
        "from 19 new branches. Count only new training. Verify at 50.")
    course.register(OUT/"registration.json",spec)


def validate(key,tag,seed,b,item,weights):
    p=folder(tag,seed,b)
    s=read(p/"summary.json")
    c=s["config"]
    assert c["method"]=="grpo" and c["origin"]==tag and c["seed"]==seed and c["budget"]==b
    assert c["source_weights"]==weights and c["group"]==4 and c["starts_per_batch"]==16
    assert c["selection_sha"]==digest(BANK/"decisions/uniform-diagnostic.json")
    assert s["weights"]==digest(p/"weights.pt")
    assert all(s[k]==item[k]for k in ("dev","stage","commands","updates","weights"))
    donor=ROOT/key[0]/str(key[1])
    change=window.diff(window.state(donor),window.state(p))
    assert item["changed"]==change and change<=128*len(COLS)
    return dict(item,arm=key[0],source=weights,summary=digest(p/"summary.json"))


def originals(points,reuse):
    previous=read(ROOT/"complete.json")["outcomes"]
    records=[]
    for key,tag in reuse.items():
        for b in ONLINE:
            v,=[p for p in previous if p["origin"]==tag and p["budget"]==b and p["seed"]==SEED]
            assert v==read(ROOT/"online"/f"{tag}-{SEED}-{b}.json")
            records.append(validate(key,tag,SEED,b,v,points[key]["weights"]))
    return records


def check():
    torch.set_num_threads(1)
    points,reuse=table()
    assert len(COLS)==20 and len(set(COLS))==20 and WIDTH==16
    reg=read(ROOT/"registration.json")
    assert all(digest(HERE/k)==v for k,v in reg["code"].items())
    assert reg["columns"]==COLS and reg["lr"]==.005 and reg["online_lr"]==.000025
    results={}
    for key,p in points.items():
        k,n=key
        f=ROOT/k/str(n)
        assert p["weights"]==digest(f/"weights.pt")==read(f/"summary.json")["weights"]
        records=read(f/"dev/rides.json")
        assert len(records)==100 and sum(v["success"]for v in records)==p["dev"]
        with patch.object(window,"COLUMNS",list(range(615,623))):
            assert window.diff(window.state(source.INIT),window.state(f))==read(f/"fit.json")["changed"]
        results[f"{k}-{n}"]=dict(dev=p["dev"],stage=p["stage"],reused=key in reuse)
    with patch.object(window,"COLUMNS",COLS):
        old=originals(points,reuse)
    assert len(old)==10
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),
        sources=results,reused=old,new=2*len(KEYS)-len(reuse)))
    print("prepared",len(KEYS),"reused",len(old)//2,"new",2*len(KEYS)-len(reuse))


def online(key,point,seed,b):
    k,n=key
    tag=f"{OUT.name}-{k}-{n}"
    donor=ROOT/k/str(n)
    assert digest(donor/"weights.pt")==point["weights"]
    old=measure.initialize
    def initialize(origin,selected):
        learner=old(origin,selected)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        window.limit(learner.net)
        return learner
    with patch.object(measure,"initialize",initialize):
        x,=transfer(tag,donor,[b],seed)
    changed=window.diff(window.state(donor),window.state(folder(tag,seed,b)))
    rec=dict(origin=tag,step=n,seed=seed,changed=changed,**x)
    report=validate(key,tag,seed,b,rec,point["weights"])
    course.register(OUT/"online"/f"{tag}-{seed}-{b}.json",report)
    return report


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    points,reuse=table()
    with patch.object(window,"COLUMNS",COLS):
        old=originals(points,reuse)
        assert old==check["reused"]
        results=[]
        for b in ONLINE:
            for seed in SEEDS:
                for key in KEYS:
                    if seed==SEED and key in reuse:continue
                    results.append(online(key,points[key],seed,b))
                    if TARGET.exists():return
        assert len(results)==38 and len({(p["arm"],p["step"],p["seed"],p["budget"])for p in old+results})==48
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,reused=old))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
