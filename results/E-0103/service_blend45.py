"""Сопоставить две непересекающиеся поправки раннего выбора на двух исходных ветвях."""
from collections import Counter
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_merge44 as merge
from service_window_training import ONLINE,TARGET,state
from service_wall45_transfer import ARMS
from verify_series import evaluate
from frontier_data import FOLDER

OUT=HERE/"blend45"
PARENTS={"main":HERE/"runs/grpo-g4-wall45-wall-first-s95007-elite-transfer/1024",
         "mix":HERE/"runs/grpo-g4-related44-first-1-s95002-elite-transfer/4096",
         "leader":merge.SOURCES44["leader"],"long":merge.SOURCES44["long"]}
# На основной ветви оба изменения уже внесены. В смешанной ветви своя настройка сервисов.
COEFFICIENTS={"main":[(w,f) for w in (-.5,0,.5,1) for f in (-.5,0,1)],
              "mix":[(w,f) for w in (0,.5,1,2) for f in (0,1)]}

def weights(k,w,f):
    m=Counter({k:1})
    m["main"]+=w
    m["leader"]+=f-w
    m["long"]-=f
    return {key:v for key,v in m.items() if v}

DESIGN={f"blend45-{key}-{i}":weights(key,*pair) for key,pairs in COEFFICIENTS.items() for i,pair in enumerate(pairs)}
DIRECT=["blend45-main-4","blend45-mix-0"]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()},
        coefficients=COEFFICIENTS,design=DESIGN,direct=DIRECT,code={f:digest(HERE/f) for f in
             ("service_merge44.py","service_wall45_transfer.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design_rule="From online 45 or the 44 blend from phase 93, add multipliers of learned main45-minus-44 (wall) and 44-minus-long43 (station) parameter deltas. Confirm disjoint support and unchanged remaining parameters. Direct controls and best dev/stage/bumps and held/native40,d32,d16 per base after excluding direct. One frozen Navigator per ride. No prep updates. Fresh GRPO restricted to F/R columns. Repeat winner and paired parent above 45 up to best budget on seed+1. Stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,f in PARENTS.items():
        s=read(f/"summary.json")
        assert s["dev"]==dict(main=45,leader=44,mix=44,long=43)[k]
        assert evaluate(f,s,ids,stages)==digest(f/"weights.pt")==read(f/"dev-native-cpu-replay.json")["weights"]
    src={k:state(v) for k,v in PARENTS.items()}
    assert len(DESIGN)==20 and len(set(ARMS["wall"])&set(ARMS["service"]))==0
    assert [DESIGN[k] for k in DIRECT]==[{"main":1},{"mix":1}]
    diff={}
    for tag,mix in DESIGN.items():
        key=tag.split("-")[1]
        w,f=COEFFICIENTS[key][int(tag.split("-")[2])]
        net=merge.synthesize(src,mix)
        changed={}
        for name,value in net.items():
            before=src[key][name]
            if name!="head.0.weight":
                assert torch.equal(before,value)
                continue
            delta=value!=before
            for arm,coefficient in (("wall",w),("service",f)):
                n=int(delta[:,ARMS[arm]].sum())
                assert bool(n)==bool(coefficient)
                delta[:,ARMS[arm]]=False
                changed[arm]=n
            assert not delta.any()
        diff[tag]=changed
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
    picks=[]
    for base,direct in zip(COEFFICIENTS,DIRECT,strict=True):
        assert read(OUT/"candidates"/direct/"dev/rides.json")==read(PARENTS[base]/"dev/rides.json")
        options=[k for k in points if k.split("-")[1]==base and k!=direct]
        winner=max(options,key=lambda k:(points[k]["dev"],points[k]["stage"],-points[k]["bumps"]))
        held=max(options,key=lambda k:tuple(points[k][i] for i in ("native","d32","d16")))
        picks.extend([direct,winner,held])
    course.register(OUT/"per-parent.json",dict(nominations=digest(OUT/"nominations.json"),picks=list(dict.fromkeys(picks))))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"start-units44/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(merge,"OUT",OUT),patch.object(merge,"DESIGN",DESIGN),patch.object(merge,"SOURCES44",PARENTS):
        if not (OUT/"per-parent.json").exists():nominate()
        picks=read(OUT/"per-parent.json")["picks"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for k in picks:
                results.append(merge.online(k,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>45:
            key=best["source"]
            direct=next(k for k in DIRECT if k.split("-")[1]==key.split("-")[1])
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
