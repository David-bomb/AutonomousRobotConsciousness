"""Измеренный возврат восьми первых команд как одна целевая функция на том же банке 48."""
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch
from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import UNITS,ONLINE,TARGET
from service_start48 import OUT as TRIAL,SOURCE
from service_start48_training import load,fresh,post
from frontier_data import FOLDER
from service_window_training import state

OUT=HERE/"firstband48"
ARMS={f"n{mode}t{int(t*1000)}":(mode,t) for t in (.025,.050,.100,.250) for mode in (1,4)}
STEPS=(16,64,256)
LR=.0001

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_start48.py","service_start48_training.py","service_head_training.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch="all native or all four rotations",steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Warm start with 16 units as in phase 150. Maximize average sum_a pi_T(a) R(a) on complete measured groups of eight first actions under fixed continuation, not a tilted target loss. Compare four temperatures and two training sets. No new input. Record expected first-action outcomes separately from physical policy wins. Direct, highest native/d32/d16/earlier per arm and separate highest dev/stage/earlier. Continue with GRPO on the same hidden units. Repeat best vs direct on a new seed if >48.")
    course.register(OUT/"registration.json",spec)

def sample(rng,opts,arm):
    return np.arange(0,3840,4//ARMS[arm][0])

def objective(q,r,t):
    return -((q/t).softmax(1)*r).sum(1).mean()

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    r=z["rewards"]
    assert x.shape==(3840,627) and torch.equal(z["q"].argmax(1),z["action"])
    prior=state(SOURCE)
    checks={}
    for arm,(mode,t) in ARMS.items():
        im=sample(None,None,arm)
        assert len(im)==960*mode
        net=fresh(x)
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        q=net.head(x[im])
        L=objective(q,r[im],t)
        grad=torch.autograd.grad(L,q,retain_graph=True)[0]
        p=(q/t).softmax(1).detach()
        theory=p*((p*r[im]).sum(1,keepdim=True)-r[im])/(t*len(im))
        assert torch.allclose(grad,theory,atol=1.e-7)
        assert not grad[r[im].max(1).values==0].any()
        L.backward()
        adam.step()
        changes=head.diff(prior,net.state_dict())
        assert changes>0
        checks[arm]=dict(changed=changes,expected=-float(L.detach()),n=len(im))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,grad=True,zero_credit_checked=True))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    rewards=z["rewards"].cuda()
    x=z["head"].cuda()
    after=post().cuda()
    net=fresh(z["head"]).cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        temp=ARMS.get(arm,(1,.25))[1]
        with patch.object(head,"objective",lambda q,r:objective(q,r,temp)):
            s=head.train(arm,step,z,x,None,[rewards])
        folder=OUT/arm/str(step)
        sd=state(folder)
        changes=head.diff(state(SOURCE),sd)
        assert (changes>0)==(step>0)
        with torch.no_grad():
            net.load_state_dict(sd)
            q=net.head(x)
            greedy=rewards.gather(1,q.argmax(1,keepdim=True)).view(-1,4)
            projected=(greedy>0).sum(0).tolist()
            activated=int((net.head[:2](after)[:,UNITS]>0).any(1).sum())
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,post_active=activated,projected_train=projected,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'firstband48-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"long48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(head,"OUT",OUT),patch.object(head,"LR",LR),patch.object(head,"LEADER",SOURCE),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh):
        nominate()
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
                for tag in dict.fromkeys(("firstband48-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
