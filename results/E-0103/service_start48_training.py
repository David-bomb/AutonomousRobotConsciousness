"""Продолжить обучение 16 нейронов первого хода из 48 по своим поездкам в четырёх ориентациях."""
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch
from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import UNITS,ONLINE,TARGET
from service_start48 import OUT as TRIAL,SOURCE
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_near48 import inputs,SOURCE as FROZEN
from rotation_probe import action_map

OUT=HERE/"start48-training"
ARMS={"native":(1,8),"rotate":(4,8),"weak":(1,2),"weakrot":(4,2),"mean":(1,8),"best":(1,8)}
STEPS=(32,128,512)
LR=.0001

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_start48.py","service_near48.py","rotation_probe.py","service_head_training.py",
             "service_window_training.py","service_window_returns.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Warm start using all existing weights including the same 16 start units from phase 104. Each of four rotations has measured first-action returns with continuation by same source. Contrast native vs rotated starts, two return tilt strengths, and mean vs best return across aligned first actions on native input. All transferred successes verified by inverse rotation. Uniform identical parent draws. Single soft CE and then restricted pooled GRPO on same units. Direct, highest native/d32/d16/earlier per arm and separate highest dev/stage/earlier. Repeat best vs direct on a new seed if >48.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for i in range(0,960,8):
        f=TRIAL/f"{i:04d}.json.npz"
        assert digest(f)==src["files"][f.name]
        with np.load(f,allow_pickle=False) as z:parts.append([torch.tensor(z[k]) for k in ("head","q","r")])
    x,q,r=map(torch.cat,zip(*parts))
    assert x.shape==(3840,627) and q.shape==r.shape==(3840,8)
    a=q.argmax(1)
    good=r[torch.arange(len(x)),a]>0
    assert all(int(good[g::4].sum())==rec["greedy"] for g,rec in enumerate(src["counts"]))
    return dict(head=x,q=q,rewards=r,action=a,won=good.long(),rescue=(~good)&(r.max(1).values>0))

def sample(rng,opts,arm):
    parent=rng.integers(960,size=96)
    orientation=rng.integers(4,size=96)%ARMS[arm][0]
    return parent*4+orientation

def fresh(x):
    return head.limited(head.policy(SOURCE/"weights.pt","cpu"))

def labels(z,arm):
    r=z["rewards"].clone()
    if arm in ("mean","best"):
        mapped=torch.stack([r[g::4][:,action_map(g,False)] for g in range(4)],1)
        assert torch.equal(mapped[:,0],r[::4])
        r[::4]=mapped.mean(1) if arm=="mean" else mapped.max(1).values
    return target(z["q"],r,ARMS[arm][1])

def post():
    x=torch.from_numpy(inputs()[2]["head"])
    return x[x[:,623]==0]

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    net=fresh(x)
    prior=state(SOURCE)
    assert len(UNITS)==16
    for k,v in state(FROZEN).items():
        if k.startswith("layers."):assert torch.equal(prior[k],v)
    frozen=post()
    assert len(frozen)==43083-960
    with torch.no_grad():
        assert not net.head[:2](frozen)[:,UNITS].any()
        assert torch.allclose(net.head(x),z["q"],atol=2.e-5)
        assert torch.equal(net.head(x).argmax(1),z["action"])
    checks={}
    for arm in ARMS:
        net=fresh(x)
        t=labels(z,arm)
        assert torch.isfinite(t).all() and torch.allclose(t.sum(1),torch.ones(len(t)))
        rng=np.random.default_rng(SEED)
        im=sample(rng,None,arm)
        assert np.array_equal(im//4,sample(np.random.default_rng(SEED),None,"native")//4)
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        head.objective(net.head(x[im]),t[im]).backward()
        adam.step()
        changes=head.diff(prior,net.state_dict())
        assert changes>0
        checks[arm]=changes
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,views=len(x),
        silent_post=len(frozen),units=UNITS,physical=read(TRIAL/"result.json")["parents"]))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    targets={k:labels(z,k).cuda() for k in ARMS}
    x=z["head"].cuda()
    after=post().cuda()
    net=fresh(z["head"]).cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,None,[targets.get(arm)])
        folder=OUT/arm/str(step)
        sd=state(folder)
        changes=head.diff(state(SOURCE),sd)
        assert (changes>0)==(step>0)
        with torch.no_grad():
            net.load_state_dict(sd)
            activated=int((net.head[:2](after)[:,UNITS]>0).any(1).sum())
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,post_active=activated,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'start48-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"columns48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(head,"OUT",OUT),patch.object(head,"LR",LR),patch.object(head,"LEADER",SOURCE),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh):
        if not (OUT/"nominations.json").exists():nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys(("start48-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
