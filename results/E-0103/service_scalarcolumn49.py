"""Поправка одной связи с координатой, расстоянием или признаком доступности."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read
from service_radial47 import policy
from service_skills46_training import service
from service_windowcolumn49 import exact
import service_head_training as head
import service_skillshift48 as core
import service_onecolumn49 as prior

OUT=HERE/"scalarcolumn49"
PREVIOUS="unitwindow49"
COLUMNS=list(range(544,552))
GROUPS=dict(position=COLUMNS[:2],relative=COLUMNS[2:4],geometry=COLUMNS[:4],
            distance=[548,550],available=[549,551],services=COLUMNS[4:],all=COLUMNS)
OLD=prior.COLUMNS
LOAD=prior.data
DESCRIPTION=("For each scalar from the original 176 agent, search a signed update to a single incoming weight. "
    "Two normalized current coordinates, two relative goal offsets of either sign, two public F/R distances "
    "and two availability bits. Adapt phase 220 crossings by dividing each required preactivation shift by the "
    "actual feature. Select on 768 native train only, full and protected modes, validate each choice with the "
    "actual full matrix. Also combine by meaning. Require joint preservation on prior fit victories for protected "
    "combinations. No replacement of input data. Continue every distinct model by GRPO on service columns. "
    "Second seed with direct reference above 48. Stop at verified 50.")


def register_design(out,driver,extra_sources,columns,groups,description):
    src=HERE/"onecolumn49"
    spec=course.phase_sources(src/"registration.json")
    assert spec["driver"]==digest(Path(prior.__file__))
    assert all(digest(HERE/f)==h for f,h in spec["code"].items())
    assert spec["weights"]==digest(prior.ACTOR/"weights.pt")and spec["bank"]==digest(prior.BANK/"result.json")
    assert spec["train"]==digest(prior.FOLDER/"train.json")and spec["held"]==digest(prior.FOLDER/"probe.json")
    assert spec["skills_val"]==digest(core.SKILLS/"validation.json")
    for f in ("service_onecolumn49","service_windowcolumn49",*extra_sources):
        spec["code"][f+".py"]=digest(HERE/(f+".py"))
    spec.update(driver=digest(driver),features=columns,groups=groups,prior=digest(src/"registration.json"),
                design=description,chunk=32)
    course.register(out/"registration.json",spec)


def register():
    register_design(OUT,Path(__file__),[],COLUMNS,GROUPS,DESCRIPTION)


def data(device):
    with patch.object(prior,"COLUMNS",OLD):
        z=LOAD(device)
    z["counts"]={}
    for c in prior.COLUMNS:
        values=z["x"][:,c]
        use=values!=0
        assert torch.isfinite(values).all()
        useful=use&z["alt"].any(1)
        z["counts"][str(c)]=dict(states=int(use.sum()),negative=int((values<0).sum()),
            rescues=int(useful.sum()),parents=int(z["idx"][useful].unique().numel()))
    return z


def options(z,c):
    use=z["fit"]&(z["x"][:,c]!=0)
    j,v=torch.where(z["alt"]&use[:,None])
    if not len(j):return []
    q,a,w=z["q"],z["a"],z["w"]
    gap=q[j,a[j]]-q[j,v]+prior.EPS
    slope=(w[:,v]-w[:,a[j]]).T
    h=z["h"][j]
    amount=gap[:,None]/slope
    d=(amount+(-h).relu())/z["x"][j,c,None]
    valid=(h.relu()+amount>=0)&torch.isfinite(d)&(d.abs()<=prior.CAP)
    raw=torch.where(valid,d,torch.nan).T.cpu().tolist()
    proposals=[]
    for unit,vals in enumerate(raw):
        for sign in (-1,1):
            values=sorted(v*sign for v in vals if sign*v>0)
            if values:
                for pos in sorted({round(t*(len(values)-1))for t in prior.QUANTILES}):
                    proposals.append([c,unit,sign*values[pos]])
    return proposals


def subset(z,c):
    active=z["x"][:,c]!=0
    return dict(feature=z["x"][active,c],**{k:z[k][active]for k in ("q","h","a","r","idx","won","fit")})


def predict(z,sub,candidates):
    u=torch.tensor([p[1]for p in candidates],device=z["x"].device)
    delta=z["x"].new_tensor([p[2]for p in candidates])
    h=sub["h"][:,u].T
    change=(h+delta[:,None]*sub["feature"][None]).relu()-h.relu()
    return sub["q"][None]+change[:,:,None]*z["w"][u,None,:]


@torch.inference_mode()
def preflight(out,register_here):
    torch.set_num_threads(1)
    z=data("cpu")
    top={}
    before=exact(z,[])
    for c in prior.COLUMNS:
        seq=options(z,c)
        if not seq:
            top[str(c)]=dict(cases=0)
            continue
        sub=subset(z,c)
        assert before==prior.rates(z,sub,sub["q"][None])[0].tolist()
        samples=[seq[i]for i in sorted({0,len(seq)//2,len(seq)-1})]
        pred=predict(z,sub,samples)
        fast=prior.rates(z,sub,pred).tolist()
        err=0.
        for change,record,approx in zip(samples,fast,pred,strict=True):
            actual=exact(z,[change])
            net=policy(prior.ACTOR/"weights.pt","cpu")
            prior.apply(net,[change])
            full=net.head(z["x"])
            values=prior.measured(z,full[None])[0][0].tolist()
            assert values==actual[:5]and record==actual
            active=z["x"][:,c]!=0
            assert torch.equal(full[~active],z["q"][~active])
            diff=float((full[active]-approx).abs().max())
            err=max(err,diff)
            assert diff<2.e-5
        top[str(c)]=dict(cases=len(seq),error=err)
    register_here()
    course.register(out/"check.json",dict(registration=digest(out/"registration.json"),before=before,
        counts=z["counts"],scores=top))
    print("checked",len(top),sum(x["cases"] for x in top.values()),"candidates")


def choose(z,screens):
    proposed={"direct":[]}
    for mode in prior.MODES:
        for name,cols in [*[(f"x{c}",[c])for c in COLUMNS],*GROUPS.items()]:
            edits=[screens[c][mode]for c in cols if screens[c][mode]]
            if edits and (mode=="free"or exact(z,edits)[5]==0):proposed[mode+name]=edits
    return proposed


@torch.inference_mode()
def evaluate(out,select):
    z=data("cuda")
    screens={c:prior.screen(z,c)for c in prior.COLUMNS}
    candidates=select(z,screens)
    distinct={}
    aliases={}
    for key,edits in candidates.items():
        name=distinct.setdefault(tuple(tuple(p)for p in edits),key)
        aliases[key]=name
    course.register(out/"screening.json",dict(registration=digest(out/"registration.json"),proposed=candidates,
        aliases=aliases,screens={str(c):digest(out/"screens"/f"{c}.json")for c in prior.COLUMNS}))
    results=[]
    for arm in distinct.values():
        edits=candidates[arm]
        predicted=exact(z,edits)
        if arm.startswith("safe"):assert predicted[5]==0
        folder=out/arm/"0"
        net=policy(prior.ACTOR/"weights.pt","cuda").requires_grad_(False)
        prior.apply(net,edits)
        cfg=dict(arm=arm,budget=0,synthesis=edits,first_change=predicted,registration=digest(out/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(prior.ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=edits,
            first_change=predicted,**service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=sorted(results,key=lambda p:p["dev"]<50)
    nominees={f'{out.name}-{p["arm"]}-0':p for p in picks}
    course.register(out/"nominations.json",dict(points=results,nominees=nominees))


def dispatch(out,previous,register_here,columns,selector):
    assert len(set(columns))==len(columns)
    with patch.multiple(prior,OUT=out,PREVIOUS=previous,COLUMNS=columns,CHUNK=32,exact=exact,
                        data=data,options=options,subset=subset,predict=predict):
        if sys.argv[1:]==["--check"]:preflight(out,register_here)
        elif not sys.argv[1:]:
            with patch.multiple(core,OUT=out,PREVIOUS=previous,register=register_here,
                                nominate=lambda:evaluate(out,selector)):core.main()
        else:raise SystemExit("Use --check or no arguments")


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,COLUMNS,choose)
