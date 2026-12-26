"""Сохранение успеха фазы 170 при добавлении одного обученного условного отклонения."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_postcredit48_v2 import load,SOURCE,BANK
from service_merge48 import greedy
from service_lesson48 import PARAMS
from frontier_data import FOLDER

from service_wake48 import measured,set_weights,OUT as WAKE
import service_oneunit48 as solo
from service_oneunit48 import UNIT,prepare

OUT=HERE/"strength49"
PREVIOUS="family49"
ONLINE_COLS=PARAMS["service"]
BOOSTS=(.0625,.125,.25,.375,.5,.625,.75,.875,1.)
INPUT=read(solo.OUT/"screening.json")["picks"]
BASE=HERE/"drop48"
SHIFTS={tag:read(BASE/"screening.json")["picks"][tag]for tag in ("minus100","minus50")}

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_wake48.py","service_oneunit48.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        prior=[digest(o/"screening.json")for o in (solo.OUT,WAKE,BASE)],sources={k:digest(BASE/k/"0/weights.pt")for k in SHIFTS},boosts=BOOSTS,shifts=SHIFTS,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Like 178 but use both 49-point preparations from 170 in place of all7. Transfer the one-unit local positive correction of 166, which reached a previously failed map. Compare the same nine strengths for each, the disabled-unit controls and unmodified preparations, plus the 144 reference. All coefficients are frozen from earlier training results. First-deviation estimates still reference the trajectories of 144. No dev labels, trajectories or individual observations used in training. GRPO on service columns. Second seed if above 48, stop at verified 50.")
    course.register(OUT/"registration.json",spec)

def variants(z):
    picks={"direct":None}
    for key in SHIFTS:
        picks[key]=dict(wake=key,unit=None)
        picks[key+"off"]=dict(wake=key,unit=INPUT["disabled"])
        donor=INPUT["localraise"]
        for j,s in enumerate(BOOSTS):
            p=dict(donor,amplitude=donor["amplitude"]*s,scale=s)
            picks[key+"unit"+str(j)]=dict(wake=key,unit=p)
    return dict(picks=picks)

def install(net,p):
    if p is None:return
    set_weights(net,SHIFTS[p["wake"]])
    solo.install(net,p["unit"])

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepare("cpu")
    for k,choices in SHIFTS.items():
        path=BASE/k/"0"
        assert read(path/"dev-native-cpu-replay.json")["weights"]==digest(path/"weights.pt")
        assert read(path/"summary.json")["dev"]==49
        assert len(choices)==7 and UNIT not in [c["unit"]for c in choices]
        assert all(set(c["dirs"])==set(range(8))for c in choices)
    cases=variants(z)["picks"]
    checks={}
    for arm,p in cases.items():
        net=policy(SOURCE/"weights.pt","cpu")
        install(net,p)
        q=net.head(z["x"])
        assert torch.equal(q[z["at"]].argmax(1),z["a"][z["at"]])
        if arm=="direct"or arm in SHIFTS:
            root=SOURCE if arm=="direct" else BASE/arm/"0"
            assert all(torch.equal(w,state(root)[k]) for k,w in net.state_dict().items())
        s,reward=measured(z,q[None])
        assert torch.equal(greedy(q,z["a"],z["idx"],z["r"]),reward[0])
        if p:
            ref=state(BASE/p["wake"]/"0")
            for k,v in net.state_dict().items():
                diff=ref[k]!=v
                if k in ("head.0.weight","head.0.bias"):diff[UNIT]=False
                if k=="head.2.weight":diff[:,UNIT]=False
                assert not diff.any()
        checks[arm]=s[0].tolist()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),verified=checks,fit=768,unused=192,
        first_unchanged=True,nominees=len(cases),shifted=2*len(BOOSTS)))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    control=variants(prepare("cuda"))
    course.register(file,dict(**control,registration=digest(OUT/"registration.json")))
    return read(file)

@torch.inference_mode()
def nominate():
    control=screening()
    assert control["registration"]==digest(OUT/"registration.json")
    results=[]
    z=prepare("cuda")
    for tag,rec in control["picks"].items():
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=rec,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        install(net,rec)
        current=net.head(z["x"])
        assert torch.equal(current[z["at"]].argmax(1),z["a"][z["at"]])
        stats,_=measured(z,current[None])
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        if tag in SHIFTS:assert read(folder/"dev/rides.json")==read(BASE/tag/"0/dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=rec,proxy=stats[0].tolist(),
                       **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys((f"{OUT.name}-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
