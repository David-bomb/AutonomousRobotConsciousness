"""Повторить метод 104 с расширением источников физических успешных действий."""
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

from service_refresh46 import OUT as OBS
from service_turn_start_train import OUT as PREVIOUS
OUT=HERE/"refresh46-training"
ARMS={"old":4,"orbit":4,"first":4,"full":4}
STEPS=(128,512,2048)
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,
        source=digest(TRIAL/"result.json"),extra=digest(OBS/"result.json"),previous=digest(PREVIOUS/"registration.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_refresh46.py","service_turn_start_train.py","service_turn_start_bank.py","service_head_training.py","service_start_units.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=head.LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Reproduce 104 including the same 45 parent, 16 dormant units, initialization, seed, optimizer settings, identical 96 draws from 960 train starts times four rotations, beta 8. Compare old training data with cumulative additions from 46. 1. First moves of winning orientations. 2. First-correction wins. 3. All wins with one correction. Physical verification for all additions in four orientations. No mirrored examples sampled. Compare original tensors to the control at all three steps. Restricted online GRPO, same direct and arm selection by held40/d32/d16/earlier plus separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1. Stop if online dev>=50 confirmed.")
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

def variants():
    z=load()
    src=read(OBS/"result.json")
    assert digest(OBS/"registration.json")==src["registration"]
    assert read(OBS/"registration.json")["baseline"]==digest(TRIAL/"result.json")
    parts=[]
    for f,h in src["files"].items():
        assert digest(OBS/f)==h
        with np.load(OBS/f,allow_pickle=False) as t:parts.append(torch.tensor(t["r"]))
    extra=torch.cat(parts,dim=0)
    assert torch.equal(z["rewards"].reshape(960,8,8)[:,:4],extra[:,0])
    data={}
    for i,arm in enumerate(ARMS):
        r=z["rewards"].clone().reshape(960,8,8)
        r[:,:4]=extra[:,i]
        r=r.reshape(-1,8)
        won=r.gather(1,z["action"][:,None])[:,0]>0
        data[arm]=dict(z,rewards=r,won=won.long(),rescue=(~won)&(r.max(1).values>0))
        assert torch.all((target(z["q"],r,BETA)*r).sum(1)>=(target(z["q"],r,0)*r).sum(1)-1.e-6)
    return data

def sample(rng,opts,arm):
    parent=rng.integers(960,size=96)
    orientation=rng.integers(8,size=96)%ARMS[arm]
    return parent*8+orientation

def check():
    torch.set_num_threads(1)
    z=variants()["old"]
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
        a,b,c,d=[sample(rngs[k],None,k) for k in ARMS]
        assert all(np.array_equal(a,v) for v in (b,c,d))
        assert np.all(a%8<4)
        used.update(map(int,c))
    assert len(used)==3840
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
    data=variants()
    z=data["old"]
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        z=data.get(arm,data["old"])
        labels=target(z["q"],z["rewards"],BETA).cuda()
        s=head.train(arm,step,z,x,None,[labels])
        folder=OUT/arm/str(step)
        changes=head.diff(state(SOURCE),state(folder))
        assert changes>0
        if arm=="old":
            ref=PREVIOUS/"rotate"/str(step)
            prior=state(ref)
            delta=max(float((v-prior[k]).abs().max()) for k,v in state(folder).items())
            course.register(folder/"replication.json",dict(max_abs=delta,exact=delta==0,reference=digest(ref/"weights.pt"),reference_dev=read(ref/"summary.json")["dev"],new_dev=s["dev"]))
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'refresh46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"azimuth46/complete.json").exists() and torch.cuda.is_available()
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
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("refresh46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
