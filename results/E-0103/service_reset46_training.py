"""Сравнить перенос обучения старту с исходной позиции и с перекрёстков изученных карт."""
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
from service_refresh46_training import variants as previous,OUT as PRIOR
from service_reset46_views import OUT as NEW,TRIAL as BASE
OUT=HERE/"reset46-training"
ARMS={"native":0,"first":1,"station":2,"both":3}
STEPS=(128,512,2048)
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,
        source=digest(TRIAL/"result.json"),extra=digest(OBS/"result.json"),previous=digest(PREVIOUS/"registration.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_refresh46.py","service_turn_start_train.py","service_turn_start_bank.py","service_head_training.py","service_start_units.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=head.LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        restarts=digest(NEW/"result.json"),paired=digest(BASE/"starts.json"),reference=digest(PRIOR/"registration.json"),
        new_code={f:digest(HERE/f) for f in ("service_refresh46_training.py","service_reset46_views.py","service_reset46.py")},
        design="Start with the exact full training arm of 134, 45 donor. Keep 48 native training draws. On the other 48 positions compare all-native to new sessions at the first other junction, a different junction with shortest published service distance, or 50/50 mix. Sample only 809 paired training parents on restarts, same parent and rotation for all three variants. All 960 original starts eligible for native draws. Equal budgets 96 x steps, same initialization including centering, same 16 neurons and outcome-based CE. Verify native control against 134. Standard restricted online GRPO, same direct and arm selection by held40/d32/d16/earlier plus separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1. Stop if online dev>=50 confirmed.")
    course.register(OUT/"registration.json",spec)

def variants():
    z=previous()["full"]
    src=read(NEW/"result.json")
    assert digest(NEW/"registration.json")==src["registration"] and digest(BASE/"result.json")==src["complete"]
    assert read(NEW/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for f,h in src["files"].items():
        assert digest(NEW/f)==h
        with np.load(NEW/f,allow_pickle=False) as t:parts.append([torch.tensor(t[k]) for k in ("head","q","r")])
    v,b,c=map(torch.cat,zip(*parts))
    x,q,r=(torch.cat((z[k],add)) for k,add in (("head",v),("q",b),("rewards",c)))
    action=q.argmax(1)
    won=r.gather(1,action[:,None])[:,0]>0
    samples=read(BASE/"starts.json")["samples"]
    by={}
    for j,item in enumerate(samples):by.setdefault(item["index"],{})[item["kind"]]=7680+4*j
    pair=np.array([[d["first"],d["station"]] for d in by.values() if len(d)==2])
    assert pair.shape==(809,2) and len(samples)==1707 and len(x)==7680+4*len(samples)
    return dict(head=x,q=q,rewards=r,action=action,won=won.long(),rescue=(~won)&(r.max(1).values>0)),pair

def sample(rng,opts,arm):
    parent=rng.integers(960,size=96)
    orientation=rng.integers(8,size=96)%4
    idx=parent*8+orientation
    # Draw restarts from a separate deterministic stream so native samples match phase 134.
    if ARMS[arm]:
        aux=np.random.default_rng(np.random.SeedSequence(parent[:4]))
        rows=aux.integers(len(opts),size=48)
        col=aux.integers(2,size=48) if arm=="both" else (ARMS[arm]-1)
        idx[-48:]=opts[rows,col]+orientation[-48:]
    return idx

def init(x):return fresh(x[:7680])

def check():
    torch.set_num_threads(1)
    z,opts=variants()
    x=z["head"]
    t=target(z["q"],z["rewards"],BETA)
    with patch.object(head,"LEADER",SOURCE):
        zero=init(x)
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
    visited=set()
    pairing={int(u):int(v) for u,v in opts}
    for _ in range(500):
        a,b,c,d=[sample(rngs[k],opts,k) for k in ARMS]
        assert all(np.array_equal(a[:48],v[:48]) and np.all(v[48:]>=7680) and np.array_equal(a%4,v%4) for v in (b,c,d))
        assert ((d==b)|(d==c)).all() and (b[48:]!=c[48:]).all()
        assert np.all(a%8<4)
        used.update(map(int,a))
        for u,v in zip(b[48:],c[48:],strict=True):
            assert pairing[int(u-u%4)]==int(v-v%4)
            visited.add(int(u-u%4))
    assert len(used)==3840
    assert visited==set(pairing)
    adam=torch.optim.Adam(zero.parameters(),lr=head.LR)
    sd={k:v.clone() for k,v in zero.state_dict().items()}
    head.objective(zero.head(x[c]),t[c]).backward()
    adam.step()
    changed=head.diff(sd,zero.state_dict())
    assert changed>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,covered=len(used),paired_parents=len(visited),phase101=digest(HERE/"start-units44/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z,opts=variants()
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        labels=target(z["q"],z["rewards"],BETA).cuda()
        s=head.train(arm,step,z,x,opts,[labels])
        folder=OUT/arm/str(step)
        changes=head.diff(state(SOURCE),state(folder))
        assert changes>0
        if arm=="native":
            ref=PRIOR/"full"/str(step)
            prior=state(ref)
            delta=max(float((v-prior[k]).abs().max()) for k,v in state(folder).items())
            course.register(folder/"replication.json",dict(max_abs=delta,exact=delta==0,reference=digest(ref/"weights.pt"),reference_dev=read(ref/"summary.json")["dev"],new_dev=s["dev"]))
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'reset46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"refresh46-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",init):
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
                for tag in dict.fromkeys(("reset46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
