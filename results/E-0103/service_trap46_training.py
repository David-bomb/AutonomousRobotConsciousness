"""Парные развилки при тупике по собственным поездкам 46 и восьми ориентациям."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from service_trap46_bank import OUT as TRIAL,SOURCE
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy

OUT=HERE/"trap46-training"
ARMS={"before":(0,1),"after":(1,1),"pre8":(0,8),"post8":(1,8)}
STEPS=(32,128,512)
BETA=8
COLUMNS=list(range(615,623))
LR=.0001

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_trap46_bank.py","service_head_training.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen parent 46. Change only 1024 weights for previous commands. Paired 271 native train parents where we observe a fork before and after the first actual dead-end arrival. Same draws for both positions in native orientation or in all eight orientations. Record all eight action outcomes at the training point, no future input at prediction. Fresh direct GRPO without preparation plus a shared step maximizing sum of native40/d32/d16/earlier and separate best individual dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50. Never rotate observations during evaluation.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"]
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as z:parts.append([torch.tensor(z[k]) for k in ("head","q","r","later")])
    x,q,r,later=map(torch.cat,zip(*parts))
    assert x.shape==(4336,627) and q.shape==r.shape==(4336,8)
    a=q.argmax(1)
    good=r[torch.arange(len(x)),a]>0
    assert torch.all(later.reshape(-1,8)==later[::8,None])
    assert src["pairs"]==digest(TRIAL/"pairs.json")
    assert torch.equal(later[::8].long(),torch.arange(542)%2)
    assert all(int(((~good)&(r.max(1).values>0)&(later==k))[::8].sum())>0 for k in (0,1))
    return dict(head=x,q=q,rewards=r,action=a,won=good.long(),rescue=(~good)&(r.max(1).values>0),later=later)

def sample(rng,opts,arm):
    which,orient=ARMS[arm]
    parent=rng.integers(271,size=96)
    orientation=rng.integers(8,size=96)%orient
    return parent*16+which*8+orientation

def fresh(x):
    return window.limit(policy(SOURCE/"weights.pt","cpu"))

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    t=target(z["q"],z["rewards"],BETA)
    u=torch.where((z["later"] & z["rescue"])[::8])[0].numpy()
    with restrict(),torch.no_grad():
        zero=fresh(x)
        assert torch.equal(zero.head(x).argmax(1),z["action"])
        assert torch.allclose(t.sum(1),torch.ones(len(x)))
        assert torch.all((t*z["rewards"]).sum(1)>=(target(z["q"],z["rewards"],0)*z["rewards"]).sum(1)-1.e-6)
    rngs={k:np.random.default_rng(SEED) for k in ARMS}
    used=set()
    for _ in range(500):
        a,b,c,d=[sample(rngs[k],u,k) for k in ARMS]
        assert np.array_equal(a+8,b) and np.array_equal(c+8,d)
        assert not (a%16).any() and np.array_equal(c//16,a//16) and np.all(c%16<8)
        used.update(map(int,c))
        used.update(map(int,d))
    assert len(used)==4336
    with restrict():
        adam=torch.optim.Adam(zero.parameters(),lr=LR)
        sd={k:v.clone() for k,v in zero.state_dict().items()}
        head.objective(zero.head(x[d]),t[d]).backward()
        adam.step()
        changed=window.diff(sd,zero.state_dict())
        assert 0<changed<=1024
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,covered=len(used),rescues_after=len(u),rescues_before=int((z["rescue"]&~z["later"])[::8].sum()),
        tilted_late_wins=int((z["later"]&z["rescue"]&(z["rewards"][torch.arange(len(x)),t.argmax(1)]>0))[::8].sum()),
        phase110=digest(HERE/"short46-training/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    labels=target(z["q"],z["rewards"],BETA).cuda()
    x=z["head"].cuda()
    opts=torch.where((z["later"] & z["rescue"])[::8])[0].numpy()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,opts,[labels])
        folder=OUT/arm/str(step)
        changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        with torch.no_grad():pred=policy(folder/"weights.pt","cuda").head(x).argmax(1).cpu()
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            corrected=int((z["rescue"]&(z["rewards"][torch.arange(len(x)),pred]>0))[::8].sum()),
                            corrected_late=int((z["later"]&z["rescue"]&(z["rewards"][torch.arange(len(x)),pred]>0))[::8].sum()),
                            lost=int(((z["won"]>0)&(z["rewards"][torch.arange(len(x)),pred]==0))[::8].sum()),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    def key(step):
        batch=[p for p in results if p["step"]==step]
        return tuple(sum(p[k] for p in batch) for k in ("native","d32","d16"))+(-step,)
    chosen=max(STEPS,key=key)
    picks.extend(p for p in results if p["step"]==chosen)
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'trap46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"short46-training/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("trap46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
