"""Использовать активацию уже обученных 16 нейронов на сервисах, сохранив первый ход."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
from service_head_training import UNITS,ONLINE,TARGET
from service_reverse46_data import OUT as TRIAL,SOURCE
from service_reverse46_training import load
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy

OUT=HERE/"station-units46-v2"
ARMS={"natural":0,"four":4,"sixteen":16}
STEPS=(128,512,2048)
BETA=32
COLUMNS=[585,586]+list(range(615,623))+[624,625]
LR=.01
OFFSET=12.

def register():
    spec=dict(replaces=digest(HERE/"station-units46/admission.json"),driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,units=UNITS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_reverse46_data.py","service_reverse46_training.py","service_head_training.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,offset=OFFSET,beta=BETA,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Start from 46. In the 16 neurons previously centered for first moves, add 12 to both coefficients for service in center to compensate for the -12 initial bias on a station. Only train 192 coefficients from center F/R, previous physical command and result. These are all zero-valued inputs at the start. Frozen output weights. Eight verified orientations of train data. Single soft CE toward observed returns beta 32 for observed failures, keep initial distribution on other states. Replace last 0/4/16 examples per batch with uniform samples where only the executed reversal won. Direct adjusted control and per-arm best held native40/d32/d16/earlier plus separate best dev/stage/earlier. Record changed choices off stations. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50. Standard Navigator throughout, no forced reversal.")
    course.register(OUT/"registration.json",spec)

def limit(net):
    net.requires_grad_(False)
    matrix=net.head[0].weight
    matrix.requires_grad_(True)
    mask=torch.zeros_like(matrix,device="cpu")
    for j in UNITS:mask[j,COLUMNS]=1.
    def restrict(g):return g*mask.to(g)
    matrix.register_hook(restrict)
    return net

def diff(a,b):
    count=0
    for name,value in a.items():
        w=b[name]
        changed=value!=w
        count+=int(changed.sum())
        if name=="head.0.weight":
            for j in UNITS:changed[j,COLUMNS]=False
        assert not changed.any() and torch.isfinite(w).all()
    assert count<=192
    return count

def sample(rng,opts,arm):
    idx=rng.integers(9248,size=96)
    extra=rng.choice(opts,size=16)
    n=ARMS[arm]
    if n:idx[-n:]=extra[-n:]
    return idx

def fresh(x):
    net=policy(SOURCE/"weights.pt","cpu")
    with torch.no_grad():net.head[0].weight[UNITS,585:587]+=OFFSET
    return limit(net)

def labels(z):
    p=target(z["q"],z["rewards"],0)
    changed=target(z["q"],z["rewards"],BETA)
    return torch.where(z["rescue"][:,None],changed,p)

@contextmanager
def restrict():
    with patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",limit),patch.object(head,"diff",diff):
        yield

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    t=labels(z)
    u=torch.where(z["reverse"])[0].numpy()
    ref=head.load()
    with restrict():
        assert ref["head"].shape==(42232,627)
        assert fresh(x).head(ref["head"][:32]).shape==(32,8)
    early=ref["head"][ref["step"]==0]
    assert len(early)==960 and not early[:,COLUMNS].any()
    assert torch.allclose(t.sum(1),torch.ones(len(x)))
    assert torch.all((t*z["rewards"]).sum(1)>=(target(z["q"],z["rewards"],0)*z["rewards"]).sum(1)-1.e-6)
    rngs={k:np.random.default_rng(SEED) for k in ARMS}
    for _ in range(500):
        a,b,c=[sample(rngs[k],u,k) for k in ARMS]
        assert np.array_equal(a[:92],b[:92]) and np.array_equal(b[:80],c[:80])
        assert np.array_equal(b[-4:],c[-4:]) and np.isin(c[-16:],u).all()
    zero=fresh(x)
    sd=state(SOURCE)
    assert diff(sd,zero.state_dict())==32
    before=policy(SOURCE/"weights.pt","cpu").head(early).detach()
    adam=torch.optim.Adam(zero.parameters(),lr=LR)
    for _ in range(4):
        adam.zero_grad(set_to_none=True)
        head.objective(zero.head(x[c]),t[c]).backward()
        adam.step()
    changed=diff(sd,zero.state_dict())
    assert 32<changed<=192 and torch.equal(zero.head(early),before)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,unchanged_start=len(early),tilted_reverse=int((z["reverse"]&(t.argmax(1)==z["back"])).sum()),
        phase106=digest(HERE/"reverse46-training/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate(ref):
    z=load()
    t=labels(z).cuda()
    x=z["head"].cuda()
    opts=torch.where(z["reverse"])[0].numpy()
    other=ref["head"][ref["head"][:,585:587].sum(1)==0].cuda()
    with torch.no_grad():before=policy(SOURCE/"weights.pt","cuda").head(other).argmax(1)
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,opts,[t])
        folder=OUT/arm/str(step)
        changes=diff(state(SOURCE),state(folder))
        assert changes>0
        with torch.no_grad():
            net=policy(folder/"weights.pt","cuda")
            pred=net.head(x).argmax(1).cpu()
            switched=int((net.head(other).argmax(1)!=before).sum())
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,off_station=switched,
                            learned_reversals=int((z["reverse"]&(pred==z["back"]))[::8].sum()),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'stationunits46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"reverse46-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    ref=head.load()
    with restrict():nominate(ref)
    with restrict():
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
                for tag in dict.fromkeys(("stationunits46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
