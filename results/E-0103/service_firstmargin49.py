"""Перенос лучшего сдвига старта с разным допуском потерь на учебных ориентациях."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from service_start49_training import load,source,ROOT
from frontier_data import FOLDER
import service_firstgreedy48 as core

OUT=HERE/"firstmargin49"
PREVIOUS="movedose49"
TAG="minus100"
SOURCE=source(TAG)
EARLIER=HERE/"first100"
DENOM=512
LIMITS=(0,1,2,4,8,12,16,24,32,3072)


def donors():
    report=read(EARLIER/"screening.json")
    assert report["registration"]==digest(EARLIER/"registration.json")
    values={}
    for layer in ("first","all"):
        for mode in ("safe","free"):
            key=layer+"four"+mode
            tag=report["paths"][key]["selected"]["1"]
            steps=report["picks"][tag]
            assert len(steps)==1
            values[layer+mode]=steps
    assert values["allfree"]==values["firstfree"] and len({steps[0][0]for steps in values.values()})==3
    return values["allfree"][0],dict(bare=[],first=values["firstsafe"],all=values["allsafe"])


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_start49_training.py","service_start49.py","service_firstgreedy48.py",
            "service_firstgreedy49.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py",
            "night.py","objectives.py","pooled_groups.py")},
        baseline=digest(ROOT/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        earlier=digest(EARLIER/"screening.json"),reference=digest(EARLIER/"complete.json"),
        proposals=donors(),denominator=DENOM,limits=LIMITS,columns=core.ONLINE_COLS,T=.25,G=4,starts=16,
        online=core.ONLINE,online_lr=.000025,epochs=2,
        design="Both unconstrained searches in 193 selected the same first scalar on 768 training parents "
        "under four orientations. Sweep 513 strengths of this scalar, alone and after the first contribution "
        "from either no-loss search. Rank complete measured first-action returns by sum, wins, fewer lost "
        "and changed and smaller strength. Bound lost successes across the same 3072 training starts, not dev. "
        "Keep unique maximizers per budget and both no-loss controls. Unchanged continuation after any attempt. "
        "Use same pooled GRPO on column 623 only, repeat best and direct if above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def sweep(z,baseline,n):
    (unit,value),_=donors()
    assert all(j!=unit for j,t in baseline)
    net=core.synth(baseline,z["x"].device)
    weight=net.head[0].weight
    start=weight[unit,623].clone()
    records=[]
    for i in range(n+1):
        weight[unit,623]=start+value*i/n
        q=net.head(z["x"])
        records.append(core.stats(z,q[None],z["fit"][4])[0])
    scores=torch.stack(records)
    assert torch.isfinite(scores).all()
    return scores.tolist()


def select(scores):
    assert scores[0][2]==0
    def best(cap):
        eligible=(i for i,v in enumerate(scores) if -v[2]<=cap)
        return max(eligible,key=lambda i:(scores[i],-i))
    result={str(k):best(k) for k in LIMITS}
    seq=[scores[i]for i in result.values()]
    assert seq==sorted(seq)
    return result


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=core.data("cpu")
    assert int(z["fit"][4].sum())==3072 and int(z["unused"].sum())==768
    (unit,value),controls=donors()
    before=read(EARLIER/"check.json")["before"]
    assert before==core.audit(z,core.synth([],"cpu"))
    reports={}
    for key,steps in controls.items():
        scores=sweep(z,steps,8)
        picks=select(scores)
        for i,v in enumerate(scores):
            net=core.synth(steps+[[unit,value*i/8]],"cpu")
            assert core.audit(z,net)["four-fit"]==v
        reports[key]=dict(initial=scores[0],end=scores[-1],levels=len(set(picks.values())))
    assert reports["bare"]["end"]==read(EARLIER/"nominations.json")["nominees"]["first100-firstfourfree1-0"]["train"]["four-fit"]
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),
        checked=27,fit=3072,unused=768,controls=reports,verified_endpoint=True))
    print("checked",reports)


@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=core.data("cuda")
    (unit,value),controls=donors()
    picks={"direct":[]}
    seen={(): "direct"}
    reports={}
    for key,steps in controls.items():
        scores=sweep(z,steps,DENOM)
        selected=select(scores)
        names={}
        for i in sorted(set([0]+list(selected.values()))):
            rec=steps+([[unit,value*i/DENOM]]if i else [])
            pairs=tuple(sorted(map(tuple,rec)))
            if pairs not in seen:
                tag=key+str(i)
                seen[pairs]=tag
                picks[tag]=rec
                assert core.audit(z,core.synth(rec,"cuda"))["four-fit"]==scores[i]
            names[str(i)]=seen[pairs]
        reports[key]=dict(scores=scores,selected=selected,names=names)
    course.register(file,dict(paths=reports,picks=picks,registration=digest(OUT/"registration.json")))
    return read(file)


if __name__=="__main__":
    with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,SOURCE=SOURCE,load=lambda:load(TAG),
                        register=register,screening=screening):
        if sys.argv[1:]==["--check"]:check()
        elif not sys.argv[1:]:core.main()
        else:raise SystemExit("Use --check or no arguments")
