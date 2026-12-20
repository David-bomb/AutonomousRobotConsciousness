"""Можно ли перенести только те решения на старте, которые дали финиш на train."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_linear48 import collapse
from service_startdelta49 import ACTOR,TAG,TEACHER,UNITS,DATA,COLUMNS,ONLINE_COLS,SOURCES,assess,data
from service_start_rescue49 import OUT as BANK,labels
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core
import service_compact48 as compact

OUT=HERE/"startproof49"
PREVIOUS="windowcolumn49"
STEPS=(16,64,256)
LR=.003
MARGIN=.025
WEIGHTS=(10,80)
ARMS={name+mode+str(lam):(name,mode,lam) for name in ("teacher","all") for mode in ("hold","fatal")for lam in WEIGHTS}


def register():
    source=read(BANK/"registration.json")
    assert source["code"]==digest(HERE/"service_start_rescue49.py")
    assert source["driver"]==digest(HERE/"service_startdelta49.py")
    assert source["actor"]==digest(ACTOR/"weights.pt") and source["teacher"]==digest(TEACHER/"weights.pt")
    assert source["outcomes"]==digest(DATA/TAG/"result.json")
    assert read(BANK/"result.json")["registration"]==digest(BANK/"registration.json")
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=source["actor"],teacher=source["teacher"],
        code={f+".py":digest(HERE/(f+".py")) for f in (*SOURCES,"service_compact48","service_start_rescue49","service_startdelta49")},
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        baseline=source["outcomes"],prior=digest(BANK/"result.json"),arms=ARMS,steps=STEPS,lr=LR,margin=MARGIN,
        units=UNITS,columns_prepare=COLUMNS,columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="After folding 16 units to 8, fit one new ReLU per action on 71 local inputs at the first state only. "
        "Only native train, i%5 != 0. First command from phase 181 if followed successfully by phase 176 on a loss, "
        "or closest successful first command on all rescuable losses. Squared positive shortfall of initial score gap "
        "plus 0.025 on selected choices. On old wins protect all original decisions or just forbid losing changes by "
        "penalizing excess response above the initial gap minus min(0.025, half the gap). Protect against wrong "
        "competing outputs on selected rescue states too. No extra inference computations. Report other 192 "
        "train starts separately. Continue all 64 steps, both references, best other per pair of target and guard if "
        "at least 49 plus any 50+ with GRPO on column 623. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def base(device,fold=True):
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    if fold:assert collapse(net,UNITS)==list(UNITS[8:])
    return net


def inputs(device):
    z=data(device)
    fit=z["fit"]
    v=z["x"][:,COLUMNS]
    z["features"]=torch.cat((v,torch.ones_like(v[:,:1])),1)
    q=base(device).head(z["x"])
    assert torch.equal(q.argmax(1),z["a"])
    gap=q.max(1,keepdim=True).values-q
    z["fold"]=q
    z["positive"]=gap+MARGIN
    z["limit"]=gap-(gap*.5).clamp(max=MARGIN)
    z["groups"]={}
    classes=torch.arange(8,device=device)[None]
    same=classes==z["a"][:,None]
    bad=z["r"]==0
    wins=(z["base"]>0)&fit
    assert int(wins.sum())==313
    for name,(pool,a) in labels(z).items():
        if name=="matched":continue
        pos=pool&fit
        targets=pos[:,None]&(classes==a[:,None])
        assert int(targets.sum())==(35 if name=="teacher"else 90)
        assert not (targets&(bad|same)).any()
        for rule in ("hold","fatal"):
            protected=(wins[:,None]&(~same if rule=="hold"else bad))|(pos[:,None]&bad)
            assert not (protected&targets).any() and not (protected|targets)[~fit].any()
            z["groups"][name,rule]=(targets,protected)
    return z


def loss(z,arm,d):
    name,mode,lam=ARMS[arm]
    positive,avoid=z["groups"][name,mode]
    response=z["features"]@d
    return ((z["positive"]-response).relu().square()*positive).sum()/positive.sum()+lam*(
        (response-z["limit"]).relu().square()*avoid).sum()/avoid.sum()


@torch.no_grad()
def network(z,d,kind):
    net=base(z["x"].device,kind!="direct")
    if kind in ARMS:
        first,last=net.head[0],net.head[2]
        bound=1+d[:-1].abs().sum(0)
        spare=list(UNITS[8:])
        first.weight[spare,544:615]=d[:-1].T
        first.weight[spare,623]=bound+d[-1]
        first.bias[spare]=-bound
        last.weight[:,spare]=torch.eye(8,device=d.device,dtype=d.dtype)
        assert not first(z["later"])[:,spare].relu().any()
        expected=z["fold"]+(z["features"]@d).relu()
        err=float((net.head(z["x"])-expected).abs().max())
        assert err<2.e-5
    return net


def check():
    torch.set_num_threads(1)
    z=inputs("cpu")
    logs={}
    for arm,(name,mode,lam) in ARMS.items():
        d=z["features"].new_zeros((72,8),requires_grad=True)
        objective=loss(z,arm,d)
        objective.backward()
        assert torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.001*d.grad/d.grad.norm()
        updated=loss(z,arm,test)
        assert 0<updated<objective
        net=network(z,test,arm)
        results=assess(z,net,"local")
        mask,neg=z["groups"][name,mode]
        assert int(mask.sum()) in (35,90)
        logs[arm]=dict(before=float(objective.detach()),after=float(updated),positive=int(mask.sum()),
            protected=int(neg.sum()),later_diff=results["later_diff"])
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=logs,first=960,
        fit=768,diagnostic=192,later=len(z["later"])))
    print("verified",len(logs),logs["teacherhold10"],logs["allfatal80"])


def point(z,arm,n):
    folder=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    d=z["features"].new_zeros((72,8))
    if n:
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,folder,[d],lambda param:loss(z,arm,param),LR,n)
    net=network(z,d.detach(),arm)
    info=assess(z,net,"direct"if arm=="direct"else "local")
    if n:
        assert int(d.detach().count_nonzero())>0
        course.register(folder/"fit.json",dict(loss=value,changed=int(d.detach().count_nonzero()),after=info))
    course.register(folder/"predicted.json",info)
    s=head.evaluate(net,folder,cfg)
    if arm=="direct":assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z=inputs("cuda")
    points=[]
    for arm,n in [("direct",0),("fold",0)]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        folder=OUT/arm/str(n)
        points.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],
            details=read(folder/"predicted.json"),**service(folder),
            **{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=[p for p in points if p["dev"]>=50]
    for p in points:
        if p["step"]in (0,64) and p not in picks:picks.append(p)
    for name in ("teacher","all"):
        for guard in ("hold","fatal"):
            best=max((p for p in points if p["arm"].startswith(name+guard) and p["step"]!=64),
                     key=lambda p:(p["dev"],p["stage"],-p["step"]))
            if best["dev"]>=49 and best not in picks:picks.append(best)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate,ONLINE_COLS=ONLINE_COLS):
            core.main()
    else:raise SystemExit("Use --check or no arguments")
