"""Перенос весов на сеть фазы 176 после обучения по двум исправлениям хода."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, state, ONLINE
import service_guard49 as guard
import service_skillshift48 as core
from service_skills46_training import service
import service_head_training as head

OUT = HERE/"doublegain49"
PREVIOUS = "cycletemp49"
ACTOR = guard.ACTOR
ROOT = HERE/"skillorder48"
DONOR = ROOT/"localreverse"/"128"
KEY = "head.0.weight"
SCALES = (.0625,.125,.25,.5,.75,1.)
FULL = list(range(544,627))
SERVICE = sorted(core.ONLINE_COLS)
REMAINING = sorted(set(FULL)-set(SERVICE))
COLUMNS = dict(all=FULL,station=SERVICE,rest=REMAINING)


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        source=digest(core.SOURCE/"weights.pt"),teacher=digest(DONOR/"weights.pt"),
        original=digest(ROOT/"registration.json"),selection=digest(ROOT/"nominations.json"),
        teacher_fit=digest(DONOR/"fit.json"),guard=digest(guard.OUT/"registration.json"),
        observations=guard.manifest(),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),scales=SCALES,part=COLUMNS,
        columns=core.ONLINE_COLS,online=ONLINE,online_lr=.000025,T=.25,G=4,starts=16,epochs=2,
        code={f:digest(HERE/f) for f in ("service_guard49.py","service_skillorder48.py","service_skillshift48.py",
            "service_skills46_training.py","service_head_training.py","service_window_training.py","service_post176.py",
            "service_post49.py","service_post48.py","service_radial47.py","service_lesson48.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        design="Transfer 181 localreverse after 128 updates on two-change service trajectories. Apply delta relative "
        "to 144 to the 176 GRPO network. Six equal doses across all 83 local input columns, only the 18 F/R tile "
        "indicators plus two observed distances, and the remaining 63 including both availability indicators. "
        "One unmodified reference. Log altered actions on retained native training states before GRPO. "
        "No inference-time changes. All 19 preparations continue GRPO. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def delta(device):
    weights = state(DONOR)
    source = state(core.SOURCE)
    assert read(ROOT/"registration.json")["weights"]==digest(core.SOURCE/"weights.pt")
    info, = (p for p in read(ROOT/"nominations.json")["points"] if p["arm"]=="localreverse" and p["step"]==128)
    assert info["weights"]==digest(DONOR/"weights.pt")
    assert set(weights)==set(source) and all(torch.equal(v,source[k]) for k,v in weights.items() if k!=KEY)
    d = weights[KEY]-source[KEY]
    assert not d[:,:544].any() and int((d!=0).sum())==read(DONOR/"fit.json")["changed"]
    return d.to(device)


def install(net,d,cols,factor):
    net.head[0].weight[:,cols]+=factor*d[:,cols]


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert len(SERVICE)==20 and len(REMAINING)==63 and 549 in REMAINING and 551 in REMAINING
    assert set(SERVICE)=={548,550}|{552+7*i+j for i in range(9) for j in (5,6)}
    x,_,q,a=guard.train_set("cpu")
    d = delta("cpu")
    raw = policy(ACTOR/"weights.pt","cpu")
    h = raw.head[0](x)
    report = {}
    transferred = []
    for key,cols in COLUMNS.items():
        net=policy(ACTOR/"weights.pt","cpu")
        install(net,d,cols,1.)
        actual = net.head(x)
        pred = net.head[2]((h+x[:,cols]@d[:,cols].T).relu())
        err = float((pred-actual).abs().max())
        assert err<2.e-5
        report[key]=dict(raw_changes=int((actual.argmax(1)!=a).sum()),changed=int((d[:,cols]!=0).sum()),error=err)
        transferred.append(net.head[0].weight)
    assert torch.allclose(transferred[0]-raw.head[0].weight,
                          (transferred[1]-raw.head[0].weight)+(transferred[2]-raw.head[0].weight))
    assert torch.equal(raw.head(x),q)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),guarded=len(a),
        variants=1+len(COLUMNS)*len(SCALES),checks=report))
    print(read(OUT/"check.json"))


@torch.inference_mode()
def nominate():
    x,_,q,a = guard.train_set("cuda")
    d = delta("cuda")
    candidates = [("direct","all",0.)]
    candidates += [(key+str(j),key,scale)for key in COLUMNS for j,scale in enumerate(SCALES)]
    results = []
    for arm,key,scale in candidates:
        folder = OUT/arm/"0"
        net = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        if scale:
            install(net,d,COLUMNS[key],scale)
        out = net.head(x)
        assert torch.isfinite(out).all()
        changes = int((out.argmax(1)!=a).sum())
        cfg = dict(arm=arm,budget=0,synthesis=dict(part=key,scale=scale),changed_actions=changes,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s = head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert changes==0 and torch.equal(q,out) and read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=cfg["synthesis"],
            changed_actions=changes,**service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees = {f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
