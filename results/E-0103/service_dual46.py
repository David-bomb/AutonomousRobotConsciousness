"""Использовать нейроны первого хода и после начала движения. Все 128 весов связаны с прошлым ходом."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET,UNITS
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from service_single46_training import load as data,SOURCE,TRIAL,TRIAL_ONE
from service_preserve46 import margin
import service_preserve46 as prep
from service_wide46 import loss

OUT=HERE/"dual46"
ARMS={"rare":.999,"low":.99,"medium":.90}
STEPS=(32,128,512)
ONLINE_COLS=list(range(512,544))
LR=.002
SCALE=8.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),units=UNITS,columns=list(range(615,623)),online_columns=ONLINE_COLS,
        source=digest(TRIAL/"result.json"),verified=digest(TRIAL_ONE/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_tiers46.py","service_single46_training.py","service_single46.py","service_preserve46.py","service_wide46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,steps=STEPS,lr=LR,scale=SCALE,margin=.04,cutoff=.25,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen 46. Only 16 x 8 incoming weights of previously repurposed neurons from actual previous move, all absent at initial state. Shift initialization by negative activation quantile of each unit on noninitial successful train states. No network or observation changes, no external memory. Compare 0.1%,1%,10% initial firing rates. Fit only these weights to verified sufficient train decisions after initial move with low gap plus all 150261 protected commands. Standard online GRPO with only 32 local CNN columns. Direct, highest held native40/d32/d16/earlier per arm and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

@torch.no_grad()
def load():
    _,v,_=data()
    x,q,r,anchor=(v[k] for k in ("head","q","rewards","won"))
    first=x[:,623].bool()
    assert (x[first,615:623]==0).all() and (x[~first,615:623].sum(1)==1).all()
    net=policy(SOURCE/"weights.pt","cpu")
    h=net.head[0](x)[:,UNITS]
    assert len(UNITS)==16 and float(h[~first].max())<0
    shifts={arm:-torch.quantile(h[anchor&~first],qt,dim=0) for arm,qt in ARMS.items()}
    candidate=torch.where(r>0,q,-torch.inf).argmax(1)
    gap=q.amax(1)-q.gather(1,candidate[:,None])[:,0]
    take=v["rescue"]&~first&(gap<=.25)
    idx=take|anchor
    a=torch.where(take,candidate,v["action"])
    m=torch.where(take,.04,torch.clamp(.5*margin(q,a),max=.04))
    weights=r.gather(1,a[:,None])[:,0]*take
    assert (gap[take]>0).all() and (weights[take]>=.85).all()
    assert int(anchor.sum())==150261 and int((v["rescue"]&~first).sum())==761
    return tuple(i[idx] for i in (x,a,m,weights,anchor)),shifts,q[idx]

def limit(net,shift):
    net.requires_grad_(False)
    w=net.head[0].weight
    if shift is not None:
        with torch.no_grad():w[UNITS,615:623]+=shift.to(w.device)[:,None]
        def restrict(g):
            result=torch.zeros_like(g)
            result[UNITS,615:623]=g[UNITS,615:623]
            return result
        w.requires_grad_(True).register_hook(restrict)
    return net

def diff(a,b):
    count=0
    for k,value in a.items():
        w=b[k]
        changed=value!=w
        count+=int(changed.sum())
        if k=="head.0.weight":changed[UNITS,615:623]=False
        assert not changed.any() and torch.isfinite(w).all()
    assert count<=128
    return count

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff),patch.object(prep,"OUT",OUT),patch.object(prep,"ARMS",{k:SCALE for k in ARMS}),patch.object(prep,"LR",LR),patch.object(prep,"loss",loss):
        yield

def check():
    torch.set_num_threads(1)
    batch,shifts,q=load()
    x,a,m,w,anchor=batch
    first=x[:,623].bool()
    reference=policy(SOURCE/"weights.pt","cpu")
    base=reference.head(x[first]).detach()
    stats={}
    for arm,move in shifts.items():
        net=limit(policy(SOURCE/"weights.pt","cpu"),move)
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        pred=net.head(x)
        assert torch.equal(net.head(x[first]),base)
        before={k:v.detach().clone() for k,v in net.state_dict().items()}
        loss(pred,a,m,w,anchor,SCALE).backward()
        opt.step()
        assert torch.equal(net.head(x[first]),base)
        changed=diff(before,net.state_dict())
        assert 0<changed<=128 and diff(state(SOURCE),net.state_dict())==128
        stats[arm]=dict(changed=changed,shifts=move.tolist(),shifted_success_commands=int(((pred.argmax(1)!=a)&anchor).sum()),
            fixed_at_initialization=int(((pred.argmax(1)==a)&~anchor).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),stats=stats,views=len(x),anchors=int(anchor.sum()),
        corrections=int((~anchor).sum()),first_unchanged=int(first.sum())))
    print({k:(v["changed"],v["shifted_success_commands"],v["fixed_at_initialization"]) for k,v in stats.items()},len(x),flush=True)

def nominate():
    batch,shifts,q=load()
    inputs=tuple(i.cuda() for i in batch)
    x,a,m,w,anchor=inputs
    first=x[:,623].bool()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with patch.object(window,"limit",lambda net:limit(net,shifts.get(arm))):
            s=prep.train(arm,step,inputs)
        folder=OUT/arm/str(step)
        changes=diff(state(SOURCE),state(folder))
        assert not step or changes==128
        with torch.no_grad():
            pred=policy(folder/"weights.pt","cuda").head(x).argmax(1)
            assert torch.equal(pred[first],a[first])
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            fixed=int(((pred==a)&~anchor).sum()),anchors_changed=int(((pred!=a)&anchor).sum()),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'dual46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"temperature46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("dual46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
