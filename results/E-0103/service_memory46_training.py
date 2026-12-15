"""Изолировать три части вектора наблюдений при обучении на объединённых учебных решениях."""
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
from service_head46_bank import OUT as TRIAL,LEADER as SOURCE
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy

OUT=HERE/"memory46-training"
ARMS={"global":list(range(512)),"agent":list(range(512,544)),"public":list(range(544,627))}
STEPS=(32,128,512)
BETA=8
LR=.000025

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=ARMS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_head46_bank.py","service_head_training.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=list(ARMS),beta=BETA,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen parent 46. For each of three arms update only connections to pooled memory, features at agent, or public non-CNN local inputs. Draw 92 anchors uniformly among 18723 actual train observations of successful parent trajectories and four observations from the 192 known one-action corrections. At anchors preserve original probabilities, otherwise tilt by observed return using beta=8. One CE, no input changes. Paired draws. Same restricted online GRPO with one direct control per arm, each best native40/d32/d16/earlier and separate best individual dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50. Never rotate observations during evaluation.")
    course.register(OUT/"registration.json",spec)

def load():
    with patch.object(head,"BANK",TRIAL),patch.object(head,"LEADER",SOURCE):
        z=head.load()
    assert len(z["head"])==42440 and z["rescue"].sum()==192 and z["won"].sum()==18723
    assert (z["rewards"][z["rescue"]].amax(1)>.84).all()
    return z

def labels(z):
    orig=target(z["q"],z["rewards"],0)
    return torch.where(z["rescue"][:,None],target(z["q"],z["rewards"],BETA),orig)

def sample(rng,opts,arm):
    return np.r_[rng.choice(opts[0],92),rng.choice(opts[1],4)]

def fresh(x):
    return window.limit(policy(SOURCE/"weights.pt","cpu"))

@contextmanager
def restrict(arm):
    with patch.object(window,"COLUMNS",ARMS[arm]),patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    t=labels(z)
    opts=head.draws(z)
    assert torch.allclose(t.sum(1),torch.ones(len(x)))
    baseline=target(z["q"],z["rewards"],0)
    assert torch.equal(t[z["won"]>0],baseline[z["won"]>0])
    assert torch.all((t*z["rewards"]).sum(1)>=(baseline*z["rewards"]).sum(1)-1.e-6)
    assert sorted(i for cols in ARMS.values() for i in cols)==list(range(627))
    rngs={k:np.random.default_rng(SEED) for k in ARMS}
    for _ in range(500):
        a,b,c=[sample(rngs[k],opts,k) for k in ARMS]
        assert np.array_equal(a,b) and np.array_equal(b,c)
        assert torch.all(z["won"][a[:92]]==1) and torch.all(z["rescue"][a[92:]])
    changed={}
    for arm in ARMS:
        with restrict(arm):
            net=fresh(x)
            with torch.no_grad():assert torch.equal(net.head(x).argmax(1),z["action"])
            adam=torch.optim.Adam(net.parameters(),lr=LR)
            sd={k:v.clone() for k,v in net.state_dict().items()}
            head.objective(net.head(x[a]),t[a]).backward()
            adam.step()
            changed[arm]=window.diff(sd,net.state_dict())
            assert 0<changed[arm]<=128*len(ARMS[arm])
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,positive=len(opts[0]),rescue=len(opts[1]),reference=digest(HERE/"trap46-training/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=load()
    t=labels(z).cuda()
    x=z["head"].cuda()
    opts=head.draws(z)
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with restrict(arm if step else "agent"):
            s=head.train(arm,step,z,x,opts,[t])
            folder=OUT/arm/str(step)
            changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        with torch.no_grad():pred=policy(folder/"weights.pt","cuda").head(x).argmax(1).cpu()
        switched=(z["won"]>0)&(pred!=z["action"])
        fixed=z["rescue"]&(z["rewards"][torch.arange(len(x)),pred]>0)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            corrected=int(fixed.sum()),corrected_tasks=len(torch.unique(z["index"][fixed])),
                            changed_won_states=int(switched.sum()),changed_won_tasks=len(torch.unique(z["index"][switched])),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[]
    for arm in ARMS:
        picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'memory46-{p["arm"]}-{p["step"]}':p for p in picks}
    for arm in ARMS:nominees[f"memory46-direct-{arm}"]=dict(results[0],restriction=arm)
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"trap46-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    if not (OUT/"nominations.json").exists():nominate()
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    repeat=[]
    def run(tag,b,seed):
        p=nominees[tag]
        with restrict(p.get("restriction",p["arm"])):
            return head.online(tag,p,b,seed)
    for b in ONLINE:
        for tag in nominees:
            results.append(run(tag,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>46:
        p=nominees[best["origin"]]
        arm=p.get("restriction",p["arm"])
        for b in ONLINE:
            for tag in dict.fromkeys((f"memory46-direct-{arm}",best["origin"])):
                repeat.append(run(tag,b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
