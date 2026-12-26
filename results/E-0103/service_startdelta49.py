"""Проверка переноса стартового решения с фазы 181 без применения поправки после хода."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED, course, digest, read
from frontier_data import FOLDER
from service_radial47 import policy, ONLINE
from service_reludose49 import ACTOR, TAG, UNITS, DATA, verified
from service_linear48 import collapse
from service_skills46_training import service
from service_post176 import source
from service_wakefirst48 import stats
import service_head_training as head
import service_skillshift48 as core

OUT = HERE / "startdelta49"
PREVIOUS = "angularrelu49"
COVERAGE = HERE/"service-followup/coverage-80-194.json"
TEACHER = HERE/"skillorder48/localreverse/128"
COLUMNS = list(range(544,615))
STRENGTH = (.25, .5, .75, 1., 1.25)
KINDS = ("mean", "tangent", "local")
RIDGE = .1
ONLINE_COLS = [623]
SOURCES = ("service_skillorder48", "service_skillshift48", "service_skills46_training", "service_reludose49",
           "service_linear48", "service_wakefirst48", "service_post176", "service_post48", "service_post49",
           "service_window_training", "service_head_training", "service_radial47", "service_coverage49",
           "own_grpo_transfer", "pooled_groups", "objectives", "night")


def register():
    spec = dict(driver=digest(Path(__file__)), device="cuda", seed=SEED, weights=digest(ACTOR/"weights.pt"),
        teacher=digest(TEACHER/"weights.pt"), coverage=digest(COVERAGE), code={f+".py":digest(HERE/(f+".py")) for f in SOURCES},
        baseline=digest(DATA/TAG/"result.json"), train=digest(FOLDER/"train.json"), held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"), steps=0, ridge=RIDGE, strengths=STRENGTH, kinds=KINDS,
        units=UNITS, columns_prepare=COLUMNS, columns=ONLINE_COLS, T=.25, G=4, starts=16, online=ONLINE, online_lr=.000025, epochs=2,
        design="Phase 176, eachnativefull. Transfer phase 181 localreverse 128 only at the first action. "
               "Mean first-layer preactivation shift or ridge projection of centered logit residuals onto the "
               "Jacobian of the 128 missing-previous-action weights. Compare with ridge on 71 public local inputs "
               "in eight released ReLUs, with a matching unmodified fold. Fit on 768 native train starts only "
               "(index modulo five nonzero); report the other 192. All first-action estimates use offline "
               "continuations of the unmodified actor and are checked as estimates, not evaluations. "
               "All 17 variants continue GRPO changing column 623 only. Repeat above 48, stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def center(x):
    return x - x.mean(1,keepdim=True)


def ridge(x,y):
    # Positive diagonal also covers constant or absent local symbols on this training slice.
    a=x.double()
    b=y.double()
    g=a.T@a + RIDGE*torch.eye(a.size(1),device=a.device,dtype=a.dtype)
    return torch.linalg.solve(g,a.T@b).float()


def data(device):
    cache,(a,_,rewards),_=verified(TAG)
    chosen=cache["step"]==0
    idx=torch.arange(960)
    assert torch.equal(cache["index"][chosen],idx)
    ref=rewards.new_zeros(960).scatter_add_(0,cache["index"],rewards[torch.arange(len(a)),a])
    values=rewards[chosen].clone()
    values[idx,a[chosen]]=ref
    _,prior=source(TAG)
    assert torch.equal(ref,torch.tensor([p["actual_return"] for p in prior]))
    assert (ref>0).sum()==389 and ((values==0)|((values>=.85)&(values<=1))).all()
    x=cache["head"][chosen].to(device)
    later=cache["head"][~chosen].to(device)
    assert (x[:,623]==1).all() and (later[:,623]==0).all() and len(later)==43720
    assert x[:,COLUMNS].abs().max()<=1
    actor=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    teacher=policy(TEACHER/"weights.pt",device).requires_grad_(False)
    for k,v in actor.state_dict().items():
        if k!="head.0.weight":
            assert torch.equal(v,teacher.state_dict()[k])
    q=actor.head(x)
    choice=a[chosen].to(device)
    assert torch.equal(q.argmax(1),choice)
    return dict(x=x, later=later, base=ref.to(device), r=values.to(device), a=choice, fit=(idx%5!=0).to(device),
                actor=actor, teacher=teacher, q=q, desired=teacher.head(x), laterq=actor.head(later))


def fit(z):
    keep=z["fit"]
    assert keep.sum()==768
    x=z["x"][keep]
    h=z["actor"].head[0](x)
    y=center(z["desired"][keep]-z["q"][keep])
    mean=(z["teacher"].head[0](x)-h).mean(0)
    w=z["actor"].head[2].weight
    jac=(h>0).float()[:,None,:]*(w-w.mean(0))[None,:,:]
    tangent=ridge(jac.flatten(0,1),y.flatten())
    local=ridge(x[:,COLUMNS],y)
    assert tangent.shape==mean.shape==(128,) and local.shape==(71,8)
    return dict(mean=mean,tangent=tangent,local=local)


def materialize(z, params, kind, scale):
    net=policy(ACTOR/"weights.pt",z["x"].device).requires_grad_(False)
    h,_,last=net.head
    if kind in ("fold","local"):
        spare=collapse(net,UNITS)
        if kind=="fold":
            return net
        coefs=(scale*params["local"]).T
        n=coefs.abs().sum(1).max().item()+.125
        assert n<16
        h.weight[torch.tensor(spare,device=coefs.device)[:,None],COLUMNS]=coefs
        h.bias[spare]=-n
        h.weight[spare,623]=2*n
        last.weight[:,spare]=torch.eye(8,device=coefs.device)
        assert not h(z["later"])[:,spare].relu().any() and (h(z["x"])[:,spare]>0).all()
    elif kind!="direct":
        assert kind in ("mean","tangent")
        h.weight[:,623]+=scale*params[kind]
    return net


def assess(z, net, kind):
    q=net.head(z["x"])
    later=net.head(z["later"])
    diff=int((later.argmax(1)!=z["laterq"].argmax(1)).sum())
    assert diff==0 and torch.isfinite(q).all()
    if kind not in ("fold","local"):
        assert torch.equal(later,z["laterq"])
    else:
        fold=materialize(z,{},"fold",0.)
        assert torch.equal(later,fold.head(z["later"]))
    result={}
    for key,mask in (("fit",z["fit"]),("unused",~z["fit"])):
        report=stats(z,q[None],mask)[0].tolist()
        result[key]=dict(total=report[0], wins=int(report[1]), lost=int(-report[2]), changed=int(-report[3]),
            teacher_agreement=int((q[mask].argmax(1)==z["desired"][mask].argmax(1)).sum()),
            mse=float(center(q[mask]-z["desired"][mask]).square().mean()))
    return dict(later_diff=diff,**result)


def variants():
    return [("direct","direct",0.),("fold","fold",0.)]+[(k+str(int(100*t)),k,t) for t in STRENGTH for k in KINDS]


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    info=read(COVERAGE)
    assert info["reference"]==ACTOR.relative_to(HERE).as_posix()
    assert info["weights"]==digest(ACTOR/"weights.pt")
    donor,=(x for x in info["candidates"] if x["point"]==TEACHER.relative_to(HERE).as_posix())
    assert donor["weights"]==digest(TEACHER/"weights.pt") and donor["additional"]==7
    z=data("cpu")
    # Synthetic ridge regression and a deterministic shape test only. The actual fit is done on CUDA.
    g=torch.Generator().manual_seed(SEED)
    a=torch.randn(128,12,generator=g)
    b=torch.randn(128,8,generator=g)
    solution=ridge(a,b)
    check_ref=torch.linalg.lstsq(torch.cat([a.double(),RIDGE**.5*torch.eye(12,dtype=torch.float64)]),
        torch.cat([b.double(),torch.zeros(12,8,dtype=torch.float64)]),driver="gels").solution
    assert torch.allclose(solution.double(),check_ref,atol=2.e-7,rtol=0.)
    params=dict(local=.005*torch.randn(71,8,generator=g),mean=.01*torch.randn(128,generator=g),
                tangent=.01*torch.randn(128,generator=g))
    controls={}
    for key,mode,scale in variants():
        if scale not in (0.,1.):
            continue
        model=materialize(z,params,mode,scale)
        if mode=="local":
            folded=materialize(z,{},"fold",0.)
            actual=center(model.head(z["x"])-folded.head(z["x"]))
            target=center(z["x"][:,COLUMNS]@params["local"])
            assert torch.allclose(actual,target,atol=2.e-5,rtol=0.)
        controls[key]=assess(z,model,mode)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),
        controls=controls, windows=len(z["x"]), later=len(z["later"]), variants=variants()))
    print("verified",len(variants()),"variants, direct and fold controls",len(z["later"]))


@torch.inference_mode()
def nominate():
    z=data("cuda")
    params=fit(z)
    course.register(OUT/"solution.json",dict(registration=digest(OUT/"registration.json"),
                                             coefs={k:v.tolist()for k,v in params.items()}))
    points=[]
    for arm,kind,scale in variants():
        net=materialize(z,params,kind,scale)
        details=assess(z,net,kind)
        folder=OUT/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=details,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        points.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            **service(folder),**{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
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
