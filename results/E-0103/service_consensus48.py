"""Сохраняются ли успешные действия в двух ориентациях учебной карты."""
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
import service_subspace47 as common
from service_radial47 import score,policy,basis,state,window
from service_symmetry47 import design as symmetry,COLUMNS
from service_post48 import rows_of,merged,mask,OUT as BANK,SOURCE
from service_lesson48 import PARAMS
from service_merge48 import greedy

from service_postcredit48_v2 import data_of,load
from service_agreement48 import OUT as REPORT,summary
OUT=HERE/"consensus48"
PREVIOUS="wakeonline48"
TEMPS={"t025":.025,"t040":.040}
FILTERS=("all","sample","paired","positive")
ARMS={f"{kind}{name}":15 for name in TEMPS for kind in FILTERS}
STEPS=(8,32,128)
LR=.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_agreement48.py","service_postcredit48_v2.py","service_start48.py","service_post48.py","service_symmetry47.py","service_radial47.py",
             "service_subspace47.py","service_lesson48.py","service_merge48.py","service_head_training.py","service_window_training.py",
             "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        base=digest(HERE/"credit48/registration.json"),native=digest(BANK/"0/result.json"),turned=digest(BANK/"1/result.json"),measure=digest(REPORT/"count-2.json"),selected=digest(OUT/"subset.json"),arms=ARMS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,
        teacher=digest(SOURCE/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Actor 144. Measured native rewards at alternate commands on failed train maps only. Compare all 1355 positive actions, 543 chosen randomly with matching gap bins and starting status, 740 comparable after rotation, or the 543 confirmed on both physical paths with identical prefix. Rewards of the 373 greedy winners at terminal only. Refit 15 coefficients on native cached activations. Matching number of updates and temperatures. No commanded actions at inference. Select by native/d32/d16/earliest per arm plus separate best dev and control, then actual GRPO on service columns. Repeat best vs control if >=48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def configs():
    data=[data_of(0),data_of(1)]
    other,stats=summary(data)
    saved=read(REPORT/"count-2.json")
    assert all(saved[k]==v for k,v in stats.items()) and saved["driver"]==digest(HERE/"service_agreement48.py")
    z,(a,b,r),rescue=data[0]
    good=(rescue>0)&(z["won"][:,None]==0)
    agree=good&(other[0]>0)
    paired=good&(other[0]>=0)
    gap=(z["q"].amax(1,keepdim=True)-z["q"]).clamp(min=0.)
    bins=torch.bucketize(gap,torch.tensor([.01,.025,.05,.10,.25,.5]))+7*(z["step"][:,None]==0).long()
    gen=torch.Generator().manual_seed(SEED)
    sample=torch.zeros_like(good)
    for k in range(14):
        rows=torch.nonzero(good&(bins==k))
        n=int((agree&(bins==k)).sum())
        sel=rows[torch.randperm(len(rows),generator=gen)[:n]]
        sample[sel[:,0],sel[:,1]]=True
        assert int((sample&(bins==k)).sum())==n
    choices=dict(all=good,sample=sample,paired=paired,positive=agree)
    assert tuple(choices)==FILTERS and [int(v.sum())for v in choices.values()]==[1355,543,740,543]
    course.register(OUT/"subset.json",dict(indices={n:torch.nonzero(t).tolist()for n,t in choices.items()},
                    parents={n:int(z["index"][t.any(1)].unique().numel())for n,t in choices.items()},
                    overlap=int((sample&agree).sum()),gap_edges=[.01,.025,.05,.10,.25,.50]))
    ref=rescue.masked_fill(good,0.)
    assert (ref>0).sum()==373
    result={}
    for name,p in choices.items():
        labels=torch.where(p,rescue,ref)
        assert torch.equal(labels[~good],rescue[~good]) and torch.equal(labels[p],r[p])
        result[name]=(z,(a,b,labels))
    return result

def select(arm):
    if arm=='direct':return 'all',.025
    for name,temp in TEMPS.items():
        if arm.endswith(name):return arm[:-len(name)],temp
    raise ValueError(arm)

def verify():
    torch.set_num_threads(1)
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    conditions=configs()
    routes={arm:select(arm)for arm in ("direct",*ARMS)}
    assert all(kind in conditions for kind,t in routes.values())
    assert routes["direct"]==("all",.025)
    assert all(conditions[k][0] is conditions["all"][0]for k in FILTERS)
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
        assert torch.equal(q.argmax(1),z["action"])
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
    assert all(checks["positive"+s]["initial"]<checks["paired"+s]["initial"]<checks["all"+s]["initial"] for s in TEMPS)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,routes=routes,folded=True,first_eight=True))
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
        kind,t=select(arm)
        with patch.object(base,"score",lambda q,*data:score(q,*data,temp=t)):
            s=base.train(arm,step,shared[kind])
        folder=OUT/arm/str(step)
        with patch.object(window,"COLUMNS",COLUMNS):changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

if __name__=="__main__":
    with patch.object(base,"SOURCE",SOURCE),patch.object(common,"SOURCE",SOURCE),patch.object(base,"ONLINE_COLS",PARAMS["service"]),patch.object(common,"check",verify),patch.object(common,"nominate",nominate):
        common.run(sys.modules[__name__])
