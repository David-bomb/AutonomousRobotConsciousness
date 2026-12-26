"""Сопоставить повороты карт по награде после первой замены при обычном продолжении."""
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
OUT=HERE/"rotjoint48"
PREVIOUS="mixfork48"
GROUPS={"native":[0],"turned":[1],"both":[0,1]}
TEMPS={"t025":0.025,"t050":0.05}
ARMS={f"{group}{kind}{name}":15 for name in TEMPS for group in GROUPS for kind in ("rescue","full")}
STEPS=(8,32,128)
LR=0.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_postcredit48_v2.py","service_start48.py","service_post48.py","service_symmetry47.py","service_radial47.py",
             "service_subspace47.py","service_lesson48.py","service_merge48.py","service_head_training.py","service_window_training.py",
             "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        base=digest(HERE/"credit48/registration.json"),bank={str(g):digest(BANK/str(g)/"result.json")for g in sorted(all_groups())},groups=GROUPS,arms=ARMS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,
        teacher=digest(SOURCE/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Frozen phase 144 seed actor. Compare given subsets of physical train orientations, each with original wins anchored (rescue) or all measured alternative returns (full). Each orientation is a fresh greedy trajectory, with measured continuation after the change, no extra information. Equal weight per parent and rotation. Same 15 angle coefficients, then online GRPO on service columns. Select best native/d32/d16/earlier per arm and separate best dev/stage/earlier, plus direct. Repeat best vs direct if >=48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def all_groups():
    return set(i for group in GROUPS.values()for i in group)

def score(q,a,beginnings,r,temp=.025):
    # The original routine divides by 960. Average the orientation-specific replicates too.
    from service_postcredit48_v2 import score as original
    return original(q,a,beginnings,r,temp=temp)/(beginnings.eq(torch.arange(len(q),device=q.device)).sum()/960.)

def configs():
    inputs={g:data_of(g)for g in sorted(all_groups())}
    groups={}
    for name,ids in GROUPS.items():
        assert len(set(ids))==len(ids)
        rows=[inputs[i]for i in ids]
        z={k:torch.cat([row[0][k]for row in rows])for k in ("head","q","action")}
        joined=torch.cat([row[1][1]+sum(len(u[1][0])for u in rows[:idx])for idx,row in enumerate(rows)])
        starts=torch.where(joined==torch.arange(len(joined)))[0]
        assert len(starts)==960*len(ids) and starts[0]==0
        assert torch.equal(joined[starts],starts)
        for tag in ("full","rescue"):
            r=torch.cat([row[1][2] if tag=="full"else row[2] for row in rows])
            data=(z["action"],joined,r)
            groups[name+tag]=(z,data)
            for t in TEMPS.values():
                expected=torch.stack([score(row[0]["q"],row[1][0],row[1][1],row[1][2] if tag=="full"else row[2],temp=t)for row in rows]).mean()
                assert torch.allclose(score(z["q"],*data,temp=t),expected,atol=2.e-7,rtol=0.)
    return groups

def select(arm):
    if arm=='direct':return next(iter(GROUPS))+'full',.025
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
    assert routes["direct"]==(next(iter(GROUPS))+"full",.025)
    assert all(conditions[g+"full"][0] is conditions[g+"rescue"][0] for g in GROUPS)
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
    assert all(checks[g+"rescue"+s]["initial"]<checks[g+"full"+s]["initial"] for s in TEMPS for g in GROUPS)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,routes=routes,folded=True,first_eight=True))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    conditions=configs()
    shared={}
    net=policy(SOURCE/"weights.pt","cpu")
    cache={}
    for kind,(z,data) in conditions.items():
        key=id(z)
        if key not in cache:
            x=z["head"]
            h,project=basis(net,x)
            cache[key]=(x.cuda(),h.cuda(),project.cuda())
        shared[kind]=(*cache[key],tuple(q.cuda() for q in data))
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
