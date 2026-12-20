"""Перенос обновления от двух родственных источников с дополнительными финишами."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE,ONLINE_COLS
from service_start48 import SOURCE
from frontier_data import FOLDER

OUT=HERE/"residual48"
PREVIOUS="gates48"
PARENT=HERE/read(HERE/"family45/registration.json")["source"]
DONORS={"sapo":HERE/"runs/sapo-g32-family45-full-s95002-leader-native-frontier/16384","grpo":HERE/"runs/grpo-g16-family45-full-s95002-leader-native-frontier/4096"}
COVERAGE=HERE/"service-followup/coverage-80-151.json"
TYPES=("conv","grid","center","explicit","output")
GROUPS={k:[k]for k in TYPES}
GROUPS.update(combined=list(TYPES),memory=["conv","grid","center"],dense=["grid","center","explicit","output"])
KEYS={"direct":("sapo","combined",0.)}
for label in GROUPS:
    for alpha in ((.25,.5,1.) if label=="combined" else (1.,)):
        for name in DONORS:
            KEYS[f"{name}{label}{int(100*alpha)}"]=(name,label,alpha)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={f.relative_to(HERE).as_posix():digest(f/"weights.pt") for f in (SOURCE,PARENT,*DONORS.values())},
        code={f:digest(HERE/f) for f in ("service_family45.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        base=digest(HERE/"family45/registration.json"),selection=digest(COVERAGE),keys=KEYS,groups=GROUPS,columns=ONLINE_COLS,
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen snapshot selection using development coverage, no route labels or individual conditional decisions. Common parent 45 of SAPO G32 and GRPO G16, both full gradients. Add each weight increment to GRPO 48, for all layers at 25/50/100 percent, then for seven module subsets separately at 100 percent. No extra inference logic. Each through identical online GRPO, repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def mask(k,t):
    result={name:torch.zeros_like(t,dtype=torch.bool)for name in TYPES}
    if k.startswith("layers."):result["conv"].fill_(True)
    elif k=="head.0.weight":
        result["grid"][:,:512]=True
        result["center"][:,512:544]=True
        result["explicit"][:,544:]=True
    else:
        assert k in ("head.0.bias","head.2.weight","head.2.bias")
        result["output"].fill_(True)
    assert (torch.stack(list(result.values())).sum(0)==1).all()
    return result

def mix(root,old,deltas,key):
    donor,kind,alpha=KEYS[key]
    updated={}
    for k,native in root.items():
        enabled=mask(k,native)
        use=torch.stack([enabled[part]for part in GROUPS[kind]]).any(0)
        updated[k]=torch.where(use,native+alpha*(deltas[donor][k]-old[k]),native)
        assert torch.isfinite(updated[k]).all()
    return updated

def statepack():
    return state(SOURCE),state(PARENT),{name:state(path)for name,path in DONORS.items()}

def check():
    torch.set_num_threads(1)
    reference=read(COVERAGE)
    root,old,models=statepack()
    assert reference["reference"]==SOURCE.relative_to(HERE).as_posix()
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    counts={}
    for name,p in DONORS.items():
        q=read(p/"summary.json")
        assert q["config"]["source_weights"]==digest(PARENT/"weights.pt")
        assert q["config"]["method"]==name and q["config"]["origin"]=="family45-full"
        assert any(z["key"]==p.relative_to(HERE).as_posix() and z["weight_hash"]==digest(p/"weights.pt") for z in reference["donors"])
        assert q["weights"]==digest(p/"weights.pt")
        assert set(old)==set(root)==set(models[name])
        for k,ref in old.items():assert ref.shape==root[k].shape==models[name][k].shape
        assert all(torch.equal(old[k],root[k])for k in old if k.startswith("layers."))
    net=policy(SOURCE/"weights.pt","cpu")
    for key in KEYS:
        donor,kind,alpha=KEYS[key]
        new=mix(root,old,models,key)
        net.load_state_dict(new)
        counts[key]=sum(int((new[k]!=root[k]).sum())for k in new)
        assert (counts[key]==0)==(key=="direct")
        for k,t in new.items():
            support=torch.stack([mask(k,t)[part]for part in GROUPS[kind]]).any(0)
            assert torch.equal(t[~support],root[k][~support])
            assert torch.allclose((t-root[k])[support],alpha*(models[donor][k]-old[k])[support],atol=2.e-6)
    assert len(KEYS)==21
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),controls=True,changed=counts))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    states=statepack()
    results=[]
    for tag in KEYS:
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=KEYS[tag],registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        net.load_state_dict(mix(*states,tag))
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":
            assert s["dev"]==48 and read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=KEYS[tag],
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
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
