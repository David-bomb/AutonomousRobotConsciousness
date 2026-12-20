"""Подготовить те же 16 нейронов только на первых шагах с исходным Navigator."""
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import BANK,LEADER,UNITS,ONLINE,TARGET
from frontier_data import FOLDER
from service_start_training import prepare,draw
from service_window_training import state

OUT=HERE/"start-units44"
ARMS={"soft":(0,False),"hard":(0,True),"repeat":(0,True)}
STEPS=(128,512,2048)
INIT=head.fresh
OFFSET=12.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),units=UNITS,
        source=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_head_bank.py","service_head_training.py","service_start_training.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=list(ARMS),offset=OFFSET,beta=8,batch=96,steps=STEPS,lr=head.LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Reuse exact first-state rows, returns, map order, draws and targets of phase 97 with more capacity (16 inactive neurons of phase 98). Same 16 units as phase 98, initialize their intercept at -12 relative to phase 98 and add 12 to absent-last-action coefficient. All parameters of those units remain trainable, standard 627->128->8 forward always. No branch or mask at inference. Measure actual post-start interference on 41272 cached training rows at every snapshot. Fresh GRPO restricted to these 16 units from control and per-arm best by held native40/d32/d16/earlier plus best preparation by dev/stage/earlier. Repeat best and direct if online >45 with seed+1, stop on verified online dev>=50. Measured changes from 97 include preparation LR .001 vs .0001.")
    course.register(OUT/"registration.json",spec)

def fresh(x):
    net=INIT(x)
    with torch.no_grad():
        net.head[0].weight[UNITS,623]+=OFFSET
        net.head[0].bias[UNITS]-=OFFSET
    return net

def options(z):
    ids=torch.where(z["step"]==0)[0]
    assert len(ids)==960 and torch.equal(z["index"][ids],torch.arange(960))
    assert torch.all(z["head"][ids,623]==1.) and torch.all(z["head"][z["step"]!=0,623]==0.)
    q=z["q"][ids]
    r=z["rewards"][ids]
    t,sel=prepare(q,r)
    out=[]
    for arm in ("soft","hard"):
        a=torch.zeros_like(z["q"])
        a[ids]=t[arm]
        out.append(a)
    return (sel,ids.numpy()),out

def sample(rng,opts,arm):
    sel,ids=opts
    return ids[draw(rng,(sel,arm),None)]

def check():
    torch.set_num_threads(1)
    z=head.load()
    opts,t=options(z)
    assert len(opts[0])==113
    x=z["head"]
    zero=fresh(x)
    with torch.no_grad():
        orig=head.policy(LEADER/"weights.pt","cpu")
        assert torch.equal(zero.head(x),orig.head(x))
        h=zero.head[:2](x)[:,UNITS]
        assert not h[z["step"]>0].any()
        assert (h[z["step"]==0].amax(0)>0).all()
    changed={}
    for arm in ARMS:
        net=fresh(x)
        adam=torch.optim.Adam(net.parameters(),lr=head.LR)
        rng=np.random.default_rng(SEED)
        for _ in range(3):
            idx=sample(rng,opts,arm)
            assert not z["step"][idx].any()
            adam.zero_grad(set_to_none=True)
            head.objective(net.head(x[idx]),t[int(ARMS[arm][1])][idx]).backward()
            adam.step()
        with torch.no_grad():
            assert torch.equal(net.head(x[z["step"]>0]),orig.head(x[z["step"]>0]))
            changed[arm]=head.diff(zero.state_dict(),net.state_dict())
            assert changed[arm]>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,noninitial=int((z["step"]>0).sum()),
        phase97=digest(HERE/"start44-training/check.json"),phase98=digest(HERE/"head44-training/check.json")))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def inspect(folder,z):
    net=head.policy(folder/"weights.pt","cuda")
    pred=net.head(z["head"].cuda()).argmax(1).cpu()
    initial=z["step"]==0
    same=pred==z["action"]
    idx=torch.where(initial)[0]
    actual=z["rewards"][idx,pred[idx]]>0
    original=z["won"][idx]>0
    return dict(other_steps_changed=int((~initial&~same).sum()),first_steps_changed=int((initial&~same).sum()),
        first_lookups=int(actual.sum()),gained=int((actual&~original).sum()),lost=int((~actual&original).sum()))

def nominate():
    z=head.load()
    opts,t=options(z)
    t=[v.cuda() for v in t]
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,opts,t)
        folder=OUT/arm/str(step)
        changes=head.diff(state(LEADER),state(folder))
        assert changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,diagnostic=inspect(folder,z),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'unitstart44-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"rescue44-course/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(head,"OUT",OUT),patch.object(head,"ARMS",ARMS),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh):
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
                for tag in dict.fromkeys(("unitstart44-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
