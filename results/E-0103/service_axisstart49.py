"""Перенос различий оценок противоположных команд только на первом шаге."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED, course, digest, read
from frontier_data import FOLDER
from service_radial47 import policy, ONLINE
from service_linear48 import collapse
from service_startdelta49 import ACTOR,TAG,TEACHER,UNITS,DATA,COLUMNS,ONLINE_COLS,RIDGE,SOURCES,assess,data,ridge,center
from service_skills46_training import service
from service_wakefirst48 import stats
from policy_impl import MOVES
import service_head_training as head
import service_skillshift48 as core

OUT = HERE/"axisstart49"
PREVIOUS = "onecolumn49"
GROUPS = dict(north=[0],east=[1],south=[2],west=[3],vertical=[0,2],horizontal=[1,3],both=[0,1,2,3])
DENOM = 128
LIMITS = (0,768)
FIXED = (32,128)


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        teacher=digest(TEACHER/"weights.pt"),origin=digest(HERE/"startdelta49/registration.json"),
        code={f+".py":digest(HERE/(f+".py")) for f in (*SOURCES,"service_startdelta49")},
        baseline=digest(DATA/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),steps=0,ridge=RIDGE,groups=GROUPS,denom=DENOM,limits=LIMITS,fixed=FIXED,
        units=UNITS,columns_prepare=COLUMNS,columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same 176 actor and 181 donor as in 215. Fit initial logit residual on 71 public features, using 768 "
        "train starts only. Transfer half the residual contrast in each pair of opposite cardinal actions from the "
        "same ridge. One-sided rectification in four spare ReLUs, each influencing two logits. Compare four polarities, "
        "two axes, or both axes. Preserve unmodified and folded references. For each grouping take 1/4 and full dose, "
        "plus largest summed reward among 129 strengths 0..1 with and without preservation of all fit wins. "
        "Break ties by wins, fewer losses, fewer changes, weaker intervention. Other 192 train maps diagnostics only. "
        "Predictions use measured unmodified continuations. Re-evaluate complete trajectories. Restrict pooled GRPO "
        "to missing-previous-action column 623 only. Repeat best vs direct above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def profile(z,keep):
    idx=torch.arange(len(keep),device=keep.device)
    a=z["a"]
    t=z["desired"].argmax(1)
    after=z["r"][idx,t]>0
    before=z["base"]>0
    flip=(a<4)&(t==(a+2)%4)
    gain=(~before)&after&keep
    lost=before&(~after)&keep
    return dict(n=int(keep.sum()),different=int(((a!=t)&keep).sum()),gained=int(gain.sum()),lost=int(lost.sum()),
        reverse_gained=int((flip&gain).sum()),reverse_lost=int((flip&lost).sum()))


def contrasts(local):
    first=local[:,:2]-local[:,2:4]
    return torch.cat((first,-first),dim=1)*.5


def synth(z,d,kind):
    net=policy(ACTOR/"weights.pt",z["x"].device).requires_grad_(False)
    if kind=="direct":
        return net,[]
    freed=collapse(net,UNITS)
    assert len(freed)==8
    if kind=="fold":
        return net,[]
    f=net.head[0]
    for k in GROUPS[kind]:
        unit=freed[k]
        bound=1+d[:,k].abs().sum()
        f.weight[unit,COLUMNS]=d[:,k]
        f.weight[unit,623]=bound
        f.bias[unit]=-bound
    return net,freed


def install(net,spare,kind,scale):
    for k in GROUPS[kind]:
        net.head[2].weight[k,spare[k]]=scale
        net.head[2].weight[(k+2)%4,spare[k]]=-scale


def predictions(z,net,spare,kind,indices):
    result=[]
    for i in indices:
        install(net,spare,kind,i/DENOM)
        q=net.head(z["x"])
        result.append(stats(z,q[None],z["fit"])[0])
    return torch.stack(result).tolist()


def select(scores):
    ranked={}
    for n in LIMITS:
        eligible=(k for k,v in enumerate(scores) if -v[2]<=n)
        ranked[str(n)]=max(eligible,key=lambda k:(scores[k],-k))
    return ranked


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    assert [v.name for v in MOVES[:4]]==["NORTH","EAST","SOUTH","WEST"]
    assert int(z["fit"].sum())==768
    details={k:profile(z,v)for k,v in (("fit",z["fit"]),("unused",~z["fit"]))}
    assert details["fit"]==dict(n=768,different=220,gained=35,lost=45,reverse_gained=24,reverse_lost=31)
    assert details["unused"]==dict(n=192,different=59,gained=3,lost=10,reverse_gained=3,reverse_lost=4)
    gen=torch.Generator().manual_seed(SEED)
    d=contrasts(.04*torch.randn(71,8,generator=gen))
    fold,_=synth(z,d,"fold")
    start=fold.head(z["x"])
    assert torch.equal(start.argmax(1),z["a"])
    s={}
    for kind,dirs in GROUPS.items():
        net,freed=synth(z,d,kind)
        assert not net.head[0](z["later"])[:,freed].relu().any()
        v=predictions(z,net,freed,kind,(0,32,128))
        best=select(v)
        assert v[best["0"]][2]==0 and v[best["768"]]>=v[best["0"]]
        expected=start.clone()
        inc=(z["x"][:,COLUMNS]@d).relu()
        for k in dirs:
            expected[:,k]+=inc[:,k]
            expected[:,(k+2)%4]-=inc[:,k]
        error=float((net.head(z["x"])-expected).abs().max())
        assert error<2.e-5
        after=assess(z,net,"local")
        assert after["fit"]["wins"]==v[-1][1] and after["later_diff"]==0
        s[kind]=dict(error=error,synthetic=v)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),teacher=details,
        tests=s,untouched_later=len(z["later"])))
    print("checked",len(s),max(p["error"]for p in s.values()),details)


@torch.inference_mode()
def nominate():
    z=data("cuda")
    keep=z["fit"]
    y=center(z["desired"][keep]-z["q"][keep])
    d=contrasts(ridge(z["x"][keep][:,COLUMNS],y))
    params={"direct":("direct",0),"fold":("fold",0)}
    traces={}
    for kind in GROUPS:
        net,spare=synth(z,d,kind)
        scores=predictions(z,net,spare,kind,range(DENOM+1))
        assert scores[0][1:]==[313.,0.,0.]
        picks=select(scores)
        traces[kind]=dict(scores=scores,picks=picks)
        for k in sorted(set(FIXED)|set(picks.values())):
            if k:
                params[kind+str(k)]=(kind,k)
    course.register(OUT/"screening.json",dict(registration=digest(OUT/"registration.json"),coefficients=d.tolist(),
        estimates=traces,distinct=params))
    points=[]
    for arm,(kind,k) in params.items():
        net,spare=synth(z,d,kind)
        if k:
            install(net,spare,kind,k/DENOM)
        details=assess(z,net,"direct" if kind=="direct" else "local")
        if k:
            assert details["fit"]["wins"]==traces[kind]["scores"][k][1]
        folder=OUT/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=dict(kind=kind,scale=k/DENOM,stats=details),registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        points.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            **service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks={f"{OUT.name}-{p['arm']}-0":p for p in points}
    course.register(OUT/"nominations.json",dict(points=points,nominees=picks))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate,ONLINE_COLS=ONLINE_COLS):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
