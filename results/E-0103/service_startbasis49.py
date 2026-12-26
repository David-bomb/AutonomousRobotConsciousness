"""Вклад координат, сервиса и окна в перенос первого хода из фазы 215."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from protocol import HERE, SEED, course, digest, read
from frontier_data import FOLDER
from service_radial47 import ONLINE
from service_startdelta49 import (ACTOR, TEACHER, UNITS, COLUMNS, ONLINE_COLS, SOURCES,
                                  TAG, DATA, RIDGE, data, center, materialize, assess, ridge)
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core

OUT=HERE/"startbasis49"
PREVIOUS="startmix49"
PRIOR=HERE/"startdelta49"
GEO=list(range(4))
RANGES=list(range(4,8))
VIEW=list(range(8,71))
BASIS=dict(geo=GEO,ranges=RANGES,view=VIEW,georanges=GEO+RANGES,geoview=GEO+VIEW,
           rangesview=RANGES+VIEW,full=GEO+RANGES+VIEW,relative=[2,3]+RANGES+VIEW,
           obstacles=GEO+RANGES+[8+7*i+1 for i in range(9)])
STRENGTHS=(75,100)
DESCRIPTION=("Estimate the centered first-action difference between 176 and 181 using ridge .1. Compare all "
    "seven nonempty subsets of geometry, F/R ranges with availability, and visible window. Also test relative "
    "coordinates plus ranges and view or geometry with ranges and just the wall plane. Same native 768 train "
    "starts, 75 and 100 percent transfer. Reproduce both full-feature baselines from 215. All subsequent "
    "observations must match fold logits. Control and all arms continue with GRPO updating only column 623. "
    "Repeat best over 48 and control on seed 95003. Stop at verified 50.")


def register_design(out,driver,extra_sources,design,settings):
    refs=read(PRIOR/"solution.json")
    assert refs["registration"]==digest(PRIOR/"registration.json")
    cfg=dict(driver=digest(driver),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        teacher=digest(TEACHER/"weights.pt"),code={f+".py":digest(HERE/(f+".py")) for f in
        (*SOURCES,"service_startdelta49",*extra_sources)},prior=digest(PRIOR/"solution.json"),
        baseline=digest(DATA/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),steps=0,units=UNITS,columns_prepare=COLUMNS,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,design=design,**settings)
    course.register(out/"registration.json",cfg)


def register():
    register_design(OUT,Path(__file__),[],DESCRIPTION,dict(basis=BASIS,ridge=RIDGE,strengths=STRENGTHS))


def fit_basis(x,y,ids):
    assert x.shape==(len(y),71) and y.shape==(len(x),8) and ids==sorted(set(ids))
    coefs=x.new_zeros(71,8)
    coefs[ids]=ridge(x[:,ids],y)
    return coefs


def design(z):
    x=z["x"][z["fit"]][:,COLUMNS]
    y=center(z["desired"][z["fit"]]-z["q"][z["fit"]])
    assert len(y)==768 and x.is_cuda
    solutions={k:fit_basis(x,y,ids)for k,ids in BASIS.items()}
    old=x.new_tensor(read(PRIOR/"solution.json")["coefs"]["local"])
    assert torch.allclose(solutions["full"],old,atol=2.e-6,rtol=0.)
    return solutions


def prove(z,coefs,scale):
    net=materialize(z,dict(local=coefs),"local",scale)
    fold=materialize(z,{},"fold",0.)
    shift=center(net.head(z["x"])-fold.head(z["x"]))
    expected=center(z["x"][:,COLUMNS]@(coefs*scale))
    assert torch.allclose(shift,expected,atol=2.e-5,rtol=0.)
    return net,assess(z,net,"local")


def preflight(z,out,checks):
    course.register(out/"check.json",dict(registration=digest(out/"registration.json"),
        fit=int(z["fit"].sum()),left=int((~z["fit"]).sum()),later=len(z["later"]),checks=checks))
    print("verified",len(checks),"synthetic solutions",len(z["later"]),"later inputs")


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    g=torch.Generator().manual_seed(SEED)
    x=torch.randn(180,71,generator=g)
    y=.05*torch.randn(180,8,generator=g)
    checks={}
    assert BASIS["full"]==list(range(71)) and len(BASIS)==9
    for name,ids in BASIS.items():
        w=fit_basis(x,y,ids)
        assert not w[sorted(set(range(71))-set(ids))].any()
        k=len(ids)
        alt=torch.linalg.lstsq(torch.cat((x[:,ids].double(),RIDGE**.5*torch.eye(k,dtype=torch.float64))),
            torch.cat((y.double(),torch.zeros(k,8,dtype=torch.float64))),driver="gels").solution
        assert torch.allclose(w[ids].double(),alt,atol=1.e-7,rtol=0.)
        _,m=prove(z,w,1.)
        assert m["later_diff"]==0
        checks[name]=dict(active=k,later=m["later_diff"])
    register()
    preflight(z,OUT,checks)


def same_ride(folder,ref):
    for split in ("stage","dev"):
        key=split+"/rides.json"
        a,b=[read(f/key)for f in (folder,ref)]
        assert len(a)==len(b)==100 and {t["name"]:t for t in a}=={t["name"]:t for t in b}


def nominate_models(out,z,solutions,levels,controls=None):
    course.register(out/"solution.json",dict(registration=digest(out/"registration.json"),
        coefs={k:v.tolist()for k,v in solutions.items()}))
    points=[]
    arms=[("direct",None,0)]+[(tag+str(i),tag,i)for i in levels for tag in solutions]
    assert len(set(m for m,_,_ in arms))==len(arms)
    for arm,tag,i in arms:
        if tag is None:
            net=z["actor"]
            details=assess(z,net,"direct")
        else:
            net,details=prove(z,solutions[tag],i/100)
        folder=out/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=details,registration=digest(out/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if tag is None:same_ride(folder,ACTOR)
        if controls and arm in controls:same_ride(folder,controls[arm])
        points.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            **service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    picks=sorted(points,key=lambda p:p["dev"]<50)
    nominees={f"{out.name}-{p['arm']}-0":p for p in picks}
    course.register(out/"nominations.json",dict(points=points,nominees=nominees))


@torch.inference_mode()
def nominate():
    z=data("cuda")
    controls={"full"+str(i):PRIOR/f"local{i}"/"0" for i in STRENGTHS}
    nominate_models(OUT,z,design(z),STRENGTHS,controls)


def dispatch(out,previous,registration,prepare,precheck):
    if sys.argv[1:]==["--check"]:precheck()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=out,PREVIOUS=previous,register=registration,nominate=prepare,ONLINE_COLS=ONLINE_COLS):
            core.main()
    else:raise SystemExit("Use --check or no arguments")


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,nominate,check)
