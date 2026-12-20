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

OUT=HERE/"turn-start45"
ARMS={"identity":1,"rotate":4,"all":8}
STEPS=(128,512,2048)
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_turn_start_bank.py","service_head_training.py","service_start_units.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=head.LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="New frozen parent 45. First actions from physically verified successful training trajectories of phase 97 transferred to rotated views. Tilt original 45 logits on the actual orientation with observed terminal return, as soft targets in 101. Compare no augmentation, four rotations and eight transformations with matched draw of training task. Same 16 trainable hidden neurons as 101, no new parameters. Direct control, best native held40/d32/d16/earlier per arm and separate best dev/stage/earlier go into restricted fresh GRPO. Repeat best and direct if online >45 with seed+1, stop on verified online dev>=50. Never rotate observations during evaluation.")

    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as z:parts.append([torch.tensor(z[k]) for k in ("head","q","r")])
    x,q,r=map(torch.cat,zip(*parts))
    assert x.shape==(7680,627) and q.shape==r.shape==(7680,8)
    a=q.argmax(1)
    good=r[torch.arange(len(x)),a]>0
    return dict(head=x,q=q,rewards=r,action=a,won=good.long(),rescue=(~good)&(r.max(1).values>0))

def sample(rng,opts,arm):
    parent=rng.integers(960,size=96)
    orientation=rng.integers(8,size=96)%ARMS[arm]
    return parent*8+orientation

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    t=target(z["q"],z["rewards"],BETA)
    with patch.object(head,"LEADER",SOURCE):
        zero=fresh(x)
    with torch.no_grad():
        orig=head.policy(SOURCE/"weights.pt","cpu")
        assert torch.equal(zero.head(x),orig.head(x)) and torch.equal(zero.head(x).argmax(1),z["action"])
        cached=head.load()["head"]
        assert torch.equal(zero.head(cached),orig.head(cached))
        a=state(head.LEADER)
        for k,w in state(SOURCE).items():
            if k.startswith("layers."):assert torch.equal(w,a[k])
        assert torch.allclose(t.sum(1),torch.ones(len(x)))
        assert torch.all((t*z["rewards"]).sum(1)>=(target(z["q"],z["rewards"],0)*z["rewards"]).sum(1)-1.e-6)
    rngs={k:np.random.default_rng(SEED) for k in ARMS}
    used=set()
    for _ in range(500):
        a,b,c=[sample(rngs[k],None,k) for k in ARMS]
        assert np.array_equal(a//8,b//8) and np.array_equal(b//8,c//8)
        assert not (a%8).any() and np.all(b%8<4)
        used.update(map(int,c))
    assert len(used)>7600
    adam=torch.optim.Adam(zero.parameters(),lr=head.LR)
    sd={k:v.clone() for k,v in zero.state_dict().items()}
    head.objective(zero.head(x[c]),t[c]).backward()
    adam.step()
    changed=head.diff(sd,zero.state_dict())
    assert changed>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,covered=len(used),phase101=digest(HERE/"start-units44/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    labels=target(z["q"],z["rewards"],BETA).cuda()
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,None,[labels])
        folder=OUT/arm/str(step)
        changes=head.diff(state(SOURCE),state(folder))
        assert changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'turnstart45-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"family45/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh):
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>45:
            for b in ONLINE:
                for tag in dict.fromkeys(("turnstart45-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
