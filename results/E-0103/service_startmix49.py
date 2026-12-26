"""Перенос стартовых решений между сетями фазы 215 до и после GRPO."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_startdelta49 import ACTOR,UNITS,COLUMNS,ONLINE_COLS,SOURCES,assess,data,center
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core

OUT=HERE/"startmix49"
PREVIOUS="pathfit49"
OLD=HERE/"startdelta49"
SEED2=SEED+1
SOURCES_215={
    "raw":(OLD/"local75/0",OLD/"local100/0"),
    "warm":(HERE/"runs/grpo-g4-startdelta49-local75-0-s95002-elite-transfer/4096",HERE/"runs/grpo-g4-startdelta49-local100-0-s95002-elite-transfer/4096")}
STRENGTHS=tuple(range(24,33))
DIVISOR=32
ARMS={source+str(k):(source,k)for source in SOURCES_215 for k in STRENGTHS}


def register():
    proof=read(HERE/"service-followup/start215.json")
    assert proof["phase"]==digest(OLD/"complete.json") and proof["tool"]==digest(HERE/"service_start215_report.py")
    assert all(f.relative_to(HERE).as_posix() in proof["different_sets"]for f in SOURCES_215["warm"])
    weights={name:[digest(f/"weights.pt")for f in folders]for name,folders in SOURCES_215.items()}
    for name,folders in SOURCES_215.items():
        for j,f in enumerate(folders):
            summary=read(f/"summary.json")
            assert summary["weights"]==weights[name][j]
            if name=="warm":
                assert read(f/"dev-native-cpu-replay.json")["weights"]==weights[name][j]and summary["dev"]==49
                assert summary["config"]["source_weights"]==weights["raw"][j]
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED2,weights=digest(ACTOR/"weights.pt"),
        code={f+".py":digest(HERE/(f+".py")) for f in (*SOURCES,"service_startdelta49","service_start215_report")},
        controls=weights,baseline=digest(HERE/"service-followup/start215.json"),train=digest(FOLDER/"train.json"),
        held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),steps=0,
        strengths=STRENGTHS,divisor=DIVISOR,arms=ARMS,columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Paired interpolation before or after 4096-budget GRPO between the 75 and 100 percent local transfers "
        "in phase 215. Use both actual endpoints, seven equally spaced inner fractions and direct 176. Verify exact "
        "endpoints against original rides, all initial choices and 43720 later public inputs. Continue every "
        "interpolation by fresh GRPO seed 95003 on column 623 only, including a direct repeat of both original "
        "raw transfers on another seed. Repeat best over 48 with reference at 95004. No policy selection by map. "
        "Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def sources(device):
    ends={key:tuple(policy(f/"weights.pt",device).requires_grad_(False)for f in pair)for key,pair in SOURCES_215.items()}
    for a,b in zip(ends["raw"],ends["warm"],strict=True):
        for k,t in a.state_dict().items():
            mask=t!=b.state_dict()[k]
            if k=="head.0.weight":
                assert mask.any()
                mask[:,623]=False
            assert not mask.any()
    for a,b in ends.values():
        for k,t in a.state_dict().items():
            mask=t!=b.state_dict()[k]
            if k=="head.0.weight":
                mask[:,623]=False
                mask[list(UNITS[8:]),544:615]=False
            if k=="head.0.bias":mask[list(UNITS[8:])]=False
            assert not mask.any()
    return ends


@torch.no_grad()
def mix(z,ends,tag):
    a,b=ends[ARMS[tag][0]]
    k=ARMS[tag][1]
    t=(k-STRENGTHS[0])/(STRENGTHS[-1]-STRENGTHS[0])
    net=policy(ACTOR/"weights.pt",z["x"].device).requires_grad_(False)
    left=a.state_dict()
    right=b.state_dict()
    state={}
    for name,w in left.items():
        v=right[name]
        state[name]=w if t==0. or torch.equal(w,v) else v if t==1. else torch.lerp(w,v,t)
    net.load_state_dict(state)
    assert torch.equal(net.head(z["later"]),a.head(z["later"]))
    assert not net.head[0](z["later"])[:,list(UNITS[8:])].relu().any()
    assert (net.head[0](z["x"])[:,list(UNITS[8:])]>0).all()
    if k in (24,32):
        ctrl=left if k==24 else right
        assert all(torch.equal(v,ctrl[name])for name,v in net.state_dict().items())
    return net


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    ends=sources("cpu")
    outcomes={}
    for tag in ARMS:
        net=mix(z,ends,tag)
        source,n=ARMS[tag]
        info=assess(z,net,"local")
        assert info["later_diff"]==0
        if n in (24,32):
            ref=ends[source][int(n==32)]
            assert torch.equal(net.head(z["x"]),ref.head(z["x"]))
        outcomes[tag]=dict(later=info["later_diff"],changed=info["fit"]["changed"])
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=outcomes,n=len(z["x"]),
        later=len(z["later"])))
    print("verified",len(outcomes),len(z["later"]),outcomes["warm32"])


@torch.inference_mode()
def nominate():
    z=data("cuda")
    ends=sources("cuda")
    results=[]
    for arm in ["direct",*ARMS]:
        net=mix(z,ends,arm) if arm!="direct" else policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        details=assess(z,net,"direct"if arm=="direct"else "local")
        folder=OUT/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=ARMS.get(arm),registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if arm=="direct":ctrl=ACTOR
        else:
            source,k=ARMS[arm]
            ctrl=SOURCES_215[source][int(k==32)] if k in (24,32)else None
        if ctrl:
            for split in ("stage","dev"):
                key=split+"/rides.json"
                assert {t["name"]:t for t in read(folder/key)}=={t["name"]:t for t in read(ctrl/key)}
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            **service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=sorted(results,key=lambda p:p["dev"]<50)
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate,ONLINE_COLS=ONLINE_COLS,SEED=SEED2):
            core.main()
    else:raise SystemExit("Use --check or no arguments")
