"""Сочетание одной изученной поправки со сдвигами семи нейронов без смены сети."""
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

OUT=HERE/"strength48"
PREVIOUS="skillshift48"
ONLINE_COLS=PARAMS["service"]
BOOSTS=(.0625,.125,.25,.375,.5,.625,.75,.875,1.)
SHIFTS=(-2.,-1.5,-1.25,-1.,-.875,-.75,-.625,-.5,-.375,-.25,-.125,0.,.125,.25,.5)
RANGES=((1,38),(39,77),(78,154))
NAMES=("localraise","locallower","bothlower")
INPUT=read(solo.OUT/"screening.json")["picks"]
SEVEN=read(WAKE/"screening.json")["picks"]["all7"]

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_wake48.py","service_oneunit48.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        prior=[digest(o/"screening.json")for o in (solo.OUT,WAKE)],names=NAMES,boosts=BOOSTS,shifts=SHIFTS,ranges=RANGES,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Freeze the phase 166 local positive unit, compare nine output strengths alone or with all seven changes from 163. Also search activation offset and strength for three phase 166 neurons, within disjoint budgets of modified train parents from the 768-fit set. Select best by first-deviation estimate and smaller loss and change counts within each range. Use remaining 192 only to report. Compare unchanged 144, all7 and disabled head unit controls. All selected weights start true GRPO on service columns. No moves or features taken from any dev case. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def variants(z):
    x=z["x"]
    result={}
    picks={"direct":None,"disabled":dict(wake=False,unit=INPUT["disabled"]),"all7":dict(wake=True,unit=None)}
    def rec(tag,scale,shift):
        d=INPUT[tag]
        return dict(d,amplitude=d["amplitude"]*scale,bias=d["bias"]+shift,source=tag,scale=scale,bias_shift=shift)
    for enable in (False,True):
        for j,s in enumerate(BOOSTS):
            picks[("joint"if enable else "single")+str(j)]=dict(wake=enable,unit=rec("localraise",s,0.))
    for tag in NAMES:
        p=INPUT[tag]
        h=x@x.new_tensor(p["weights"])+p["bias"]
        assert (h[z["at"]].max()+max(SHIFTS))<0
        points=[(s,t)for s in BOOSTS for t in SHIFTS]
        scores=[]
        for j in range(0,len(points),16):
            vals=points[j:j+16]
            scale,shift=x.new_tensor(vals).T
            value=(h[None]+shift[:,None]).relu()*scale[:,None]*p["amplitude"]
            pred=z["q0"].expand(len(vals),-1,-1).clone()
            pred[:,:,p["direction"]]+=value
            stats,_=measured(z,pred)
            scores+=stats.tolist()
        result[tag]=dict(points=points,scores=scores)
        for k,(lo,hi) in enumerate(RANGES):
            eligible=[j for j,s in enumerate(scores)if lo<=-int(s[3])<=hi]
            if not eligible:continue
            pos=max(eligible,key=lambda j:scores[j][:4])
            picks[tag+str(k)]=dict(wake=False,unit=rec(tag,*points[pos]),range=k,estimate=scores[pos][:4],hold=scores[pos][4])
    return dict(picks=picks,paths=result)

def install(net,p):
    if p is None:return
    if p["wake"]:set_weights(net,SEVEN)
    solo.install(net,p["unit"])

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=prepare("cpu")
    assert len(SEVEN)==7 and UNIT not in [c["unit"]for c in SEVEN]
    assert all(set(c["dirs"])==set(range(8))for c in SEVEN)
    cases=variants(z)["picks"]
    checks={}
    for arm,p in cases.items():
        net=policy(SOURCE/"weights.pt","cpu")
        install(net,p)
        q=net.head(z["x"])
        assert torch.equal(q[z["at"]].argmax(1),z["a"][z["at"]])
        if arm in ("direct","disabled","all7","single8"):
            root=dict(direct=SOURCE,all7=WAKE/"all7"/"0",disabled=solo.OUT/"disabled"/"0",single8=solo.OUT/"localraise"/"0")[arm]
            assert all(torch.equal(w,state(root)[k]) for k,w in net.state_dict().items())
        s,reward=measured(z,q[None])
        assert torch.equal(greedy(q,z["a"],z["idx"],z["r"]),reward[0])
        if p and "estimate" in p:assert s[0,:4].tolist()==p["estimate"]
        checks[arm]=s[0].tolist()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),verified=checks,fit=768,unused=192,
        first_unchanged=True,nominees=len(cases),range_selections=len(cases)-len(BOOSTS)*2-3))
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
