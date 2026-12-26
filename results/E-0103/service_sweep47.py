"""Уточнение температуры и длины подготовки по заменам на неудачных картах."""
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
import service_subspace47 as common
from service_radial47 import score,policy,basis,state,window,SOURCE
from service_symmetry47 import design as symmetry,COLUMNS
from service_near47 import inputs,OUT as BANK

OUT=HERE/"sweep47"
PREVIOUS="direct47"
REF=HERE/"credit47/rescuehigh/128"
TEMPS={"t040":.040,"t050":.050,"t060":.060,"t075":.075,"t100":.100,"t150":.150}
ARMS={f"{kind}{name}":15 for name in TEMPS for kind in ("rescue",)}
STEPS=(64,128,256,512)
LR=.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        reference=digest(REF/"weights.pt"),code={f:digest(HERE/f) for f in ("service_credit47.py","service_near47.py","service_symmetry47.py","service_radial47.py","service_subspace47.py")},
        base=digest(HERE/"credit47/registration.json"),bank=digest(BANK/"result.json"),arms=ARMS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,
        teacher=digest(base.TEACHER/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Use train47 rescue returns on failures; winners retain original terminal credit only. Six temperatures and four preparation lengths. Match result of phase 141 at 0.05, step 128. No changes to placement of 15 angular parameters. Nominate direct, reference, best per temperature by held native/d32/d16/earlier, separate best dev/stage/earlier. Continue with GRPO and repeat direct vs best above 47 as in 141.")
    course.register(OUT/"registration.json",spec)

from service_credit47 import load,configs

def select(arm):
    for name,temp in TEMPS.items():
        if arm.endswith(name):return arm[:-len(name)],temp
    raise ValueError(arm)

def verify():
    torch.set_num_threads(1)
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["dev"]==47
    conditions=configs()
    checks={}
    for arm in ARMS:
        kind,t=select(arm)
        z,data=conditions[kind]
        x=z["head"]
        h,proj=basis(net,x)
        gain=torch.zeros(15,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        idx=design(arm)
        assert idx.shape==(8,24,15) and torch.linalg.matrix_rank(idx.reshape(-1,15))==15
        q=base.change(x,h,net,base.delta_from(proj,idx,gain))
        assert torch.allclose(q,net.head(x),atol=2.e-5)
        if kind!="legacy":assert torch.equal(q.argmax(1),z["action"])
        L=-score(q,*data,temp=t)
        assert 0< -float(L.detach())<1
        L.backward()
        torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
        opt.step()
        delta=base.delta_from(proj,idx,gain.detach())
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        assert torch.allclose(base.change(x,h,net,delta),copy.head(x),atol=2.e-5)
        with patch.object(window,"COLUMNS",COLUMNS):
            changed=window.diff(state(SOURCE),copy.state_dict())
        assert 0<changed<=128*len(COLUMNS)
        checks[arm]=dict(views=len(x),initial=-float(L.detach()),changed=changed)
    assert read(REF/"dev-native-cpu-replay.json")["dev"]==48
    assert abs(checks["rescuet050"]["initial"]-read(HERE/"credit47/check.json")["checks"]["rescuehigh"]["initial"])<1.e-6
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,folded=True))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    conditions=configs()
    shared={}
    net=policy(SOURCE/"weights.pt","cpu")
    for kind,(z,data) in conditions.items():
        x=z["head"]
        h,project=basis(net,x)
        shared[kind]=(x.cuda(),h.cuda(),project.cuda(),tuple(q.cuda() for q in data))
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        kind,t=select(arm) if step else ("both",.025)
        with patch.object(base,"score",lambda q,*data:score(q,*data,temp=t)):
            s=base.train(arm,step,shared[kind])
        folder=OUT/arm/str(step)
        with patch.object(window,"COLUMNS",COLUMNS):changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    replica=next(p for p in results if p["arm"]=="rescuet050" and p["step"]==128)
    original=state(REF)
    repeated=state(OUT/"rescuet050/128")
    errors={k:float((v-repeated[k]).abs().max()) for k,v in original.items()}
    course.register(OUT/"reproduced.json",dict(reference=digest(REF/"weights.pt"),weights=replica["weights"],errors=errors,dev=replica["dev"]))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    for extra in (replica,top):
        if extra not in picks:picks.append(extra)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

if __name__=="__main__":
    with patch.object(common,"check",verify),patch.object(common,"nominate",nominate):
        common.run(sys.modules[__name__])
