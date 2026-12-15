"""Оптимизировать возврат целых известных успешных поездок на учебных картах."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from service_transfer46 import load as bank,SOURCE,PROOF,CACHE,COLUMNS,N
from service_orbit46 import OUT as RUNS
from service_single46 import OUT as ONE

OUT=HERE/"tape46"
ARMS={"t010":.010,"t025":.025,"t050":.050,"tokens":None}
STEPS=(16,64,256)
LR=.000025
ONLINE_COLS=list(range(512,544))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        original=digest(CACHE/"result.json"),verified=digest(PROOF/"result.json"),first=digest(RUNS/"result.json"),one=digest(ONE/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_transfer46.py","service_tiers46.py","service_single46_training.py","service_proof46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Full-batch offline initialization on 3923 successful native train tapes across 8 orientations. Optimize sum of actual discounted-by-excess terminal return times probability of matching every command on the tape, divided by 7680 training tasks. Multiple distinct successful tapes per task are disjoint events. This restricted expected return is a lower bound with all other trajectories credited zero for this preparation only. T=.010/.025/.050 compared to standard token CE weighted by return at T=.025. Frozen CNN and outputs, only the 38 incoming columns. Same GRPO reward and T=.25 online, only 32 local CNN columns. Direct, highest held native40/d32/d16/earlier per arm and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    x,a,start,ids=bank()
    values={}
    for folder in (RUNS,ONE):
        info=read(folder/"result.json")
        assert info["registration"]==digest(folder/"registration.json") and read(folder/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
        for f,h in info["files"].items():assert digest(folder/f)==h
    rows=read(FOLDER/"train.json")["native"]
    native={}
    for f in read(RUNS/"result.json")["files"]:
        native.update(read(RUNS/f))
    assert len(native)==len(rows)==960
    tapes=[native[rows[i//8]["task_id"]]["records"][i%8] for i in ids[:N]]
    for file in read(PROOF/"result.json")["files"]:
        tapes.extend(t for t in read(ONE/Path(file).with_suffix(".json")) if t["success"])
    assert len(tapes)==len(start)==3923 and sum(t["steps"] for t in tapes)==len(x)==208749
    for i,t in enumerate(tapes):
        assert t["success"] and t["reward"]=="log-linear-exp" and .85<=t["actual_return"]<=1.
        assert t["commands"]=="".join(map(str,a[start[i]:start[i]+t["steps"]]))
        assert (ids[i],t["commands"]) not in values
        values[ids[i],t["commands"]]=t["actual_return"]
    steps=torch.tensor(np.r_[start,len(a)],dtype=torch.long)
    ret=torch.tensor(list(values.values()),dtype=torch.float64)
    group=torch.repeat_interleave(torch.arange(len(ret)),steps.diff())
    return x,torch.as_tensor(a,dtype=torch.long),steps,ret,group

def objective(q,a,steps,ret,group,temperature):
    logp=(q/(temperature or .025)).log_softmax(1).gather(1,a[:,None])[:,0]
    if temperature is None:return -(logp*ret[group]).mean()
    total=torch.cat((logp.new_zeros(1,dtype=torch.float64),logp.cumsum(0,dtype=torch.float64)))
    return -(total[steps].diff().exp()*ret).sum()/7680

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    x,a,steps,ret,group=load()
    initial={}
    with patch.object(window,"COLUMNS",COLUMNS):
        net=window.limit(policy(SOURCE/"weights.pt","cpu"))
        with torch.no_grad():q=net.head(x)
        assert int((q.argmax(1)!=a).sum())==1050
        for arm,temp in ARMS.items():initial[arm]=float(objective(q,a,steps,ret,group,temp))
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        objective(net.head(x),a,steps,ret,group,.025).backward()
        opt.step()
        changed=window.diff(state(SOURCE),net.state_dict())
        assert 0<changed<=4864
    gen=torch.Generator().manual_seed(SEED)
    scores=torch.randn(7,8,generator=gen,dtype=torch.float64)*.01
    scores.requires_grad_(True)
    boundaries=torch.tensor([0,2,6,7])
    groups=torch.tensor([0,0,1,1,1,1,2])
    sample=a[:7]
    for temp in (.025,None):
        def f(v):return objective(v,sample,boundaries,ret[:3],groups,temp)
        assert torch.autograd.gradcheck(f,(scores,))
        pr=(scores/.025).softmax(1)[torch.arange(7),sample]
        exact=-sum(pr[j:k].prod()*ret[i] for i,(j,k) in enumerate(zip(boundaries,boundaries[1:])))/7680 if temp else -(pr.log()*ret[:3][groups]).mean()
        assert torch.allclose(exact,f(scores),atol=1.e-14)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        tapes=len(ret),direct_product=True,gradcheck=True,initial_loss=initial))
    print(read(OUT/"check.json"),flush=True)

def train(arm,step,inputs):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    net=window.limit(policy(SOURCE/"weights.pt","cuda"))
    if step:
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        x,a,bounds,ret,group=inputs
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            adam.zero_grad(set_to_none=True)
            L=objective(net.head(x),a,bounds,ret,group,ARMS[arm])
            L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(L.detach())
            if n%128==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),n=n,total=total,
                           arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            q=net.head(x)
            mistakes=(q.argmax(1)!=a).long()
            mismatch=torch.cat((mistakes.new_zeros(1),mistakes.cumsum(0)))[bounds].diff()
            course.register(folder/"fit.json",dict(mean_loss=total/step,expected=float(-objective(q,a,bounds,ret,group,.025)),
                gained=int((mismatch[N:]==0).sum()),lost=int((mismatch[:N]>0).sum()),changed_commands=int(mistakes[:150261].sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    data=tuple(t.cuda() for t in load())
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with patch.object(window,"COLUMNS",COLUMNS):
            s=train(arm,step,data)
            folder=OUT/arm/str(step)
            changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'tape46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"matched46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        if not (OUT/"nominations.json").exists():nominate()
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
                for tag in dict.fromkeys(("tape46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
