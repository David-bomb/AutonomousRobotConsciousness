"""Сравнить перенос физически проверенных решений в поворотах из GRPO 45."""
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import BANK,UNITS,ONLINE,TARGET
from service_start_units import fresh
from service_turn_start_bank import OUT as TRIAL,SOURCE
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state

from service_entry46 import SOURCE as NEW
from service_turn_start_train import load
from service_leaf_training import policy
from service_head46_bank import OUT as OBS
from contextlib import contextmanager

OUT=HERE/"repeat-start46"
SEEDS=(SEED+1,SEED+2,SEED+3)
ARMS={f"{kind}-{seed}":(kind,seed) for kind in ("redo","resume") for seed in SEEDS}
STEPS=(512,1024)
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=[digest(x/"weights.pt") for x in (SOURCE,NEW)],units=UNITS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_turn_start_train.py","service_turn_start_bank.py","service_head_training.py","service_start_units.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=head.LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Reproduce 104 with three independent preparation seeds. Same first-move targets of 45 and verified outcomes from 97 using four rotations. Compare new initialization of 16 dormant units on 45 to continuation of already trained 16 units from 46. Other parameters identical. Paired draws. Count subsequent decisions changed on 41480 noninitial train inputs of 46. Select each arm by mean held40/d32/d16/earlier over its three seeds, pass all three and best individual dev/stage/earlier to GRPO. Unmodified 45 and 46 direct controls. Repeat best and corresponding direct with new online seed when above 46, stop when online >=50 verified.")
    course.register(OUT/"registration.json",spec)

def sample(rng,opts,arm):
    return rng.integers(960,size=96)*8+rng.integers(8,size=96)%4

def intact(folder):
    def make(x):return head.limited(policy(folder/"weights.pt","cpu"))
    return make

@contextmanager
def restrict(arm):
    k,seed=ARMS.get(arm,("resume" if arm=="direct46" else "direct45",SEED))
    parent=NEW if k=="resume" else SOURCE
    init=fresh if k=="redo" else intact(parent)
    with patch.object(head,"OUT",OUT),patch.object(head,"LEADER",parent),patch.object(head,"SEED",seed),patch.object(head,"ARMS",{x:(0,False) for x in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",init):
        yield

def cache():
    with patch.object(head,"BANK",OBS),patch.object(head,"LEADER",NEW):
        z=head.load()
    early=z["step"]==0
    assert int(early.sum())==960 and int((~early).sum())==41480
    return z["head"][~early],z["action"][~early]

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    t=target(z["q"],z["rewards"],BETA)
    post,actions=cache()
    ref=policy(SOURCE/"weights.pt","cpu")
    current=policy(NEW/"weights.pt","cpu")
    assert head.diff(state(SOURCE),state(NEW))>0
    assert torch.allclose(t.sum(1),torch.ones(len(t)))
    with torch.no_grad():
        assert torch.equal(current.head(post).argmax(1),actions)
        assert torch.equal(ref.head(x).argmax(1),z["action"])
    changes={}
    for seed in SEEDS:
        a=np.random.default_rng(seed)
        b=np.random.default_rng(seed)
        for _ in range(500):
            idx=sample(a,None,"redo")
            assert np.array_equal(idx,sample(b,None,"resume")) and (idx%8<4).all()
        for arm in (f"redo-{seed}",f"resume-{seed}"):
            with restrict(arm):
                net=head.fresh(x)
                initial=(ref if arm.startswith("redo") else current)
                assert torch.equal(initial.head(x),net.head(x))
                sd={k:v.clone() for k,v in net.state_dict().items()}
                adam=torch.optim.Adam(net.parameters(),lr=head.LR)
                head.objective(net.head(x[idx]),t[idx]).backward()
                adam.step()
                changes[arm]=head.diff(sd,net.state_dict())
                assert changes[arm]>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changes,views=len(x),
        matched_draws=500*96*len(SEEDS),noninitial=len(post),phase104=digest(HERE/"turn-start45/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    t=target(z["q"],z["rewards"],BETA).cuda()
    x=z["head"].cuda()
    post,actions=cache()
    results=[]
    for arm,step in [("direct45",0),("direct46",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with restrict(arm):
            s=head.train(arm,step,z,x,None,[t])
            folder=OUT/arm/str(step)
            changes=head.diff(state(head.LEADER),state(folder))
        assert not step or changes>0
        with torch.no_grad():
            net=policy(folder/"weights.pt","cpu")
            shifted=int((net.head(post).argmax(1)!=actions).sum())
            p=net.head(z["head"]).argmax(1)
            picked=int((z["rewards"][torch.arange(len(p)),p][::8]>0).sum())
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            post=shifted,positive=picked,**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=results[:2]
    for k in ("redo","resume"):
        batch=[p for p in results if p["arm"].startswith(k)]
        def criterion(u):
            return tuple(sum(p[m] for p in batch if p["step"]==u) for m in ("native","d32","d16"))+(-u,)
        step=max(STEPS,key=criterion)
        picks.extend(p for p in batch if p["step"]==step)
    best=max(results[2:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if best not in picks:picks.append(best)
    course.register(OUT/"nominations.json",dict(points=results,nominees={f'repeatstart46-{p["arm"]}-{p["step"]}':p for p in picks}))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"memory46-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    proof=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and proof["registration"]==digest(OUT/"registration.json")
    nominate()
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    repeat=[]
    for b in ONLINE:
        for tag,p in nominees.items():
            with restrict(p["arm"]):results.append(head.online(tag,p,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>46:
        arm=nominees[best["origin"]]["arm"]
        ctrl="direct45" if arm.startswith("redo") or arm=="direct45" else "direct46"
        for b in ONLINE:
            for tag in dict.fromkeys((f"repeatstart46-{ctrl}-0",best["origin"])):
                p=nominees[tag]
                with restrict(p["arm"]):repeat.append(head.online(tag,p,b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=proof["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
