"""Первая замена действия после GRPO. Учитывать ли успешные отклонения на выигранных картах."""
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

OUT=HERE/"postcredit48b"
PREVIOUS="orientation48"
TEMPS={"t0125":.0125,"t025":.025,"t050":.050}
ARMS={f"{kind}{name}":15 for name in TEMPS for kind in ("rescue","full")}
STEPS=(8,32,128)
LR=.001

def design(arm):
    assert arm in ARMS
    return symmetry("angle")

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_start48.py","service_post48.py","service_symmetry47.py","service_radial47.py",
             "service_subspace47.py","service_lesson48.py","service_merge48.py","service_head_training.py","service_window_training.py",
             "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        base=digest(HERE/"credit48/registration.json"),bank=digest(BANK/"0/result.json"),arms=ARMS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,
        teacher=digest(SOURCE/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Start with the exact 144 online GRPO 48. Post48 original training orientation. Keep terminal reward and all positive one-step deviations from failed train trajectories, include or exclude other actions actually successful on previous wins. Score the first change followed by the frozen original policy. No positive credit on unsupported actions. Compare three temperatures. Direct and highest native/d32/d16/earlier per arm and separate top dev/stage/earlier, then GRPO on the 20 observed service inputs. Repeat best vs direct if >=48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def data_of(g):
    root=BANK/str(g)
    src=read(root/"result.json")
    reg=read(root/"registration.json")
    assert reg["rotation"]==g and src["registration"]==digest(root/"registration.json")
    assert reg["train"]==digest(base.FOLDER/"train.json") and reg["actor"]==digest(SOURCE/"weights.pt")
    assert reg["code"]==digest(HERE/"service_post48.py")
    assert digest(root/"returns.npy")==src["data"]
    for k,h in src["files"].items():assert digest(root/k)==h
    native,rows,tapes,first=rows_of(g)
    z=merged(root,src["files"])
    allowed=torch.from_numpy(mask(z))
    z={k:torch.from_numpy(a) for k,a in z.items()}
    r=torch.tensor(np.load(root/"returns.npy",allow_pickle=False))
    i,a=z["index"],z["action"]
    beginnings=torch.where(z["step"]==0)[0]
    assert torch.equal(i[beginnings],torch.arange(960))
    assert torch.equal(z["step"],torch.arange(len(i))-beginnings[i])
    end=torch.cat([beginnings[1:]-1,torch.tensor([len(i)-1])])
    expected=torch.tensor([t["actual_return"] for t in tapes])
    assert torch.equal(r[end,a[end]],expected)
    original=torch.zeros_like(r)
    original[end,a[end]]=expected
    alt=r.clone()
    alt[torch.arange(len(r)),a]=0
    assert torch.equal(alt+original,r)
    assert not alt[~allowed].any() and torch.isfinite(r).all()
    assert ((r==0)|((r>=.85)&(r<=1))).all()
    assert int(torch.count_nonzero(alt))==src["counts"]["wins"]
    w=z["won"]>0
    assert torch.equal(w,expected[i]>0)
    assert int(torch.count_nonzero(alt[~w]))==src["counts"]["rescue_win"]
    assert int(torch.count_nonzero(alt[w]))==src["counts"]["retain_win"]
    assert int(torch.count_nonzero(original))==src["counts"]["original"]
    assert torch.equal(greedy(z["q"],a,i,r),expected)
    assert torch.equal(z["q"].argmax(1),a)
    # First deviations have all eight physically observed choices available.
    first_values=torch.tensor([[d["actual_return"]for d in p["rides"]] for p in first])
    for n in range(1,8):
        other=z["q"].roll(n,dims=1)
        chosen=other[beginnings].argmax(1)
        assert not (chosen==a[beginnings]).any()
        assert torch.equal(greedy(other,a,i,r),first_values[torch.arange(960),chosen])
    no_alt=alt.clone()
    no_alt[w]=0
    no_alt+=original
    return z,(a,beginnings[i],r),no_alt

def load():
    z,data,no_alt=data_of(0)
    return z,data

def configs():
    z,(a,start,r),no_alt=data_of(0)
    return dict(rescue=(z,(a,start,no_alt)),full=(z,(a,start,r)))

def select(arm):
    if arm=='direct':return 'full',.025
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
    assert routes["direct"]==("full",.025)
    assert torch.equal(conditions["full"][0]["q"],conditions["rescue"][0]["q"])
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
    assert all(checks["rescue"+s]["initial"]<checks["full"+s]["initial"] for s in TEMPS)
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
