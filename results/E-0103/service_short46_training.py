"""Сокращённые поездки лидера 46. Обучать только четыре выхода диагоналей с разной силой привязки."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import ONLINE,TARGET
from service_short46_bank import OUT as TRIAL,SOURCE
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from diagonal_restricted import restrict as limit

OUT=HERE/"short46-training"
ARMS={"tenth":.1,"third":1/3,"full":1.}
STEPS=(128,512,2048,8192)
LR=.001

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),rows=[4,5,6,7],
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_short46_bank.py","diagonal_restricted.py","service_head_training.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen parent 46. Only four diagonal rows of final layer. On all 372 successful short46-v2 train rides draw parent, orientation and step uniformly. Return weighted single categorical cross entropy over eight actions, target interpolates between the frozen parent distribution at T=.25 and actual command with fractions .1, 1/3 and 1. Matched draws. Same restricted GRPO for direct, native40/d32/d16/earlier winner per arm and optional best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50. No manual inference changes.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as z:parts.append([torch.tensor(z[k]) for k in ("h","q","action","reward","lengths")])
    h,q,a,w,lengths=map(torch.cat,zip(*parts))
    n=src["counts"]["commands"]
    assert h.shape==(n,128) and q.shape==(n,8) and lengths.shape==(372*8,) and int(lengths.sum())==n
    assert (w>=.85).all() and (w<=1).all() and ((a>=0)&(a<8)).all()
    return h,q,a.long(),w,np.r_[0,np.cumsum(lengths.numpy())]

def sample(rng,b):
    parent=rng.integers(372,size=96)
    orientation=rng.integers(8,size=96)
    i=parent*8+orientation
    return rng.integers(b[i],b[i+1])

def diff(a,b):
    count=0
    for name,value in a.items():
        w=b[name]
        assert torch.isfinite(w).all()
        if name.startswith("head.2."):
            count+=int((value!=w).sum())
            assert torch.equal(value[:4],w[:4])
        else:assert torch.equal(value,w)
    assert count<=516
    return count

def loss(q,t,w):
    return -(F.log_softmax(q/.25,1)*t).sum(1).mul(w).mean()

def goal(q,a,arm):
    frac=ARMS[arm]
    return (q/.25).softmax(1)*(1-frac)+F.one_hot(a,8).to(q)*frac

def check():
    torch.set_num_threads(1)
    h,q,a,w,b=load()
    rng=np.random.default_rng(SEED)
    ids=np.concatenate([sample(rng,b) for _ in range(500)])
    assert np.unique(np.searchsorted(b[1:],ids,side="right")).size==372*8
    idx=ids[:96]
    sd=state(SOURCE)
    stats={}
    for arm in ARMS:
        net=policy(SOURCE/"weights.pt","cpu")
        limit(net)
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        u=net.head[2](h[idx])
        assert torch.equal(u.argmax(1),q[idx].argmax(1))
        t=goal(q[idx].double(),a[idx],arm)
        assert torch.allclose(t.sum(1),torch.ones(len(idx),dtype=t.dtype))
        v=u.detach().double().requires_grad_()
        ww=w[idx].double()
        g,=torch.autograd.grad(loss(v,t,ww),v)
        assert torch.allclose(g,4*((v/.25).softmax(1)-t)*ww[:,None]/len(idx),atol=1.e-12)
        loss(u,t.float(),w[idx]).backward()
        assert not net.head[2].weight.grad[:4].any()
        opt.step()
        changed=diff(sd,net.state_dict())
        assert changed>0
        stats[arm]=changed
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=stats,views=len(h),
        matched_draws=len(ids),diagonal=int((a>=4).sum()),initial_correct=int(((a>=4)&(q.argmax(1)==a)).sum()),
        tested_orientations=372*8,analysis=digest(HERE/"short46-v2/result.json")))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(head,"OUT",OUT),patch.object(head,"limited",limit),patch.object(head,"diff",diff):
        yield

def train(arm,step,h,q,a,w,b):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net=policy(SOURCE/"weights.pt","cuda")
    limit(net)
    if step:
        labels=goal(q,a,arm)
        adam=torch.optim.Adam(net.head[2].parameters(),lr=LR)
        rng=np.random.default_rng(SEED)
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            rng.bit_generator.state=p["rng"]
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            idx=torch.as_tensor(sample(rng,b),device="cuda")
            adam.zero_grad(set_to_none=True)
            L=loss(net.head[2](h[idx]),labels[idx],w[idx])
            L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(L.detach())
            if n%512==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,n=n,total=total,
                           arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            pred=net.head[2](h).argmax(1)
            course.register(folder/"fit.json",dict(loss=total/step,diagonals=int((pred>=4).sum()),
                correct_diag=int(((pred==a)&(a>=4)).sum()),correct_axis=int(((pred==a)&(a<4)).sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    h,q,a,w,b=load()
    h,q,a,w=(x.cuda() for x in (h,q,a,w))
    results=[]
    for arm,step in [("direct",0)]+[(k,budget) for budget in STEPS for k in ARMS]:
        s=train(arm,step,h,q,a,w,b)
        folder=OUT/arm/str(step)
        changes=diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'short46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"fork46-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("short46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
