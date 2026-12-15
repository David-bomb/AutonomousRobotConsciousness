"""Повторное обучение на фактических заменах нового кандидата 48."""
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
from service_near48 import inputs,OUT as BANK,SOURCE

OUT=HERE/"credit48"
PREVIOUS="family48"
REF=HERE/"credit47/rescuehigh/128"
TEMPS={"t025":.025,"t050":.050,"t075":.075}
ARMS={f"{kind}{name}":15 for name in TEMPS for kind in ("near","wide")}
STEPS=(16,64,128,256)
LR=.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        reference=digest(REF/"weights.pt"),code={f:digest(HERE/f) for f in ("service_train48.py","service_near48.py","service_symmetry47.py","service_radial47.py","service_subspace47.py")},
        base=digest(HERE/"credit47/registration.json"),bank=digest(BANK/"result.json"),arms=ARMS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,
        teacher=digest(SOURCE/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Use new train48 outcomes on 960 maps. Retain all original terminal successes, all start rescues, compare measured alternatives on failed rides with logit gaps up to 0.25 vs 0.50. Three temperatures and four preparation lengths. Same 15 angular parameters as in phase 141. Direct, best per condition by held native/d32/d16/earlier and separate best dev/stage/earlier. Continue with GRPO and repeat direct vs best above 47 as in 141.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(BANK/"result.json")
    assert digest(BANK/"registration.json")==src["registration"] and read(BANK/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert digest(BANK/"returns.npy")==src["data"]
    rows,tapes,z,allowed=inputs()
    r=torch.tensor(np.load(BANK/"returns.npy",allow_pickle=False))
    z={k:torch.from_numpy(a) for k,a in z.items()}
    i,a=z["index"],z["action"]
    beginnings=torch.where(z["step"]==0)[0]
    assert torch.equal(i[beginnings],torch.arange(960))
    assert torch.equal(z["step"],torch.arange(len(i))-beginnings[i])
    end=torch.cat([beginnings[1:]-1,torch.tensor([len(i)-1])])
    expected=torch.tensor([t["actual_return"] for t in tapes])
    assert torch.equal(r[end,a[end]],expected)
    w=z["won"]>0
    original=torch.zeros_like(r)
    original[end,a[end]]=expected
    alt=r.clone()
    alt[torch.arange(len(r)),a]=0
    assert torch.equal(alt+original,r)
    assert not alt[~torch.from_numpy(allowed)].any() and torch.isfinite(r).all()
    assert ((r==0)|((r>=.85)&(r<=1))).all()
    assert int(torch.count_nonzero(alt))==src["counts"]["wins"]
    assert not alt[w].any() and not allowed[w.numpy()].any()
    assert int(torch.count_nonzero(alt[~w]))==src["counts"]["rescue_win"]
    assert int(torch.count_nonzero(original))==376
    return z,(a,beginnings[i],r)


def configs():
    z,data=load()
    a,start,r=data
    won=z["won"]>0
    q=z["q"]
    assert torch.equal(q.argmax(1),a)
    limited=r.clone()
    keep=(q.max(1,keepdim=True).values-q<=.25)|(z["step"][:,None]==0)
    limited[~keep]=0
    assert torch.equal(limited[won],r[won]) and torch.count_nonzero(limited)<torch.count_nonzero(r)
    return dict(near=(z,(a,start,limited)),wide=(z,data))


def select(arm):
    for name,temp in TEMPS.items():
        if arm.endswith(name):return arm[:-len(name)],temp
    raise ValueError(arm)

def verify():
    torch.set_num_threads(1)
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["dev"]==48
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
    assert read(REF/"dev-native-cpu-replay.json")["dev"]==48
    assert all(checks["near"+s]["initial"]<=checks["wide"+s]["initial"]+1.e-7 for s in TEMPS)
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
        kind,t=select(arm) if step else ("wide",.025)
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
    with patch.object(base,"SOURCE",SOURCE),patch.object(common,"check",verify),patch.object(common,"nominate",nominate):
        common.run(sys.modules[__name__])
