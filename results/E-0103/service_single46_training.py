"""Сопоставить предложения с успешных лент и проверенные одноходовые замены."""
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
from service_orbit46_views import OUT as TRIAL,SOURCE
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy

from service_family46 import COLUMNS
from service_memory46_training import labels,fresh

from service_single46 import OUT as TRIAL_ONE
from service_tiers46 import load as bank,sample

OUT=HERE/"single46-training"
ARMS=("all","solo","initial","later")
STEPS=(32,128,512)
ONLINE_COLS=list(range(512,544))
LR=.000025
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        source=digest(TRIAL/"result.json"),verified=digest(TRIAL_ONE/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_tiers46.py","service_single46.py","service_family46.py","service_memory46_training.py","service_orbit46_views.py","service_head_training.py","service_window_returns.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,anchors=92,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Full transferred train tape control at same seed from 124. Compare all confirmed sufficient choices with first and later only. Use actual return after exactly one difference followed by frozen greedy continuation. Preserve original teacher probabilities for 92 anchor inputs, tilt by observed return on four target positions. No labels from evaluations. Same 38 input columns, same paired minibatch quantiles. Independent reproduction of 124 all before online measurements. Standard online GRPO with only 32 local CNN columns. Direct, highest held native40/d32/d16/earlier per arm and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    z,opts,_=bank()
    q=read(TRIAL_ONE/"result.json")
    assert q["registration"]==digest(TRIAL_ONE/"registration.json")
    spec=read(TRIAL_ONE/"registration.json")
    assert spec["actor"]==digest(SOURCE/"weights.pt") and spec["cache"]==digest(TRIAL/"result.json")
    restored=torch.zeros_like(z["rewards"])
    offset=0
    for name in read(TRIAL/"result.json")["files"]:
        path=TRIAL_ONE/Path(name).with_suffix(".json")
        assert digest(path)==q["files"][path.name]
        with np.load(TRIAL/name,allow_pickle=False) as t:
            i,j=np.where(t["r"]>0)
            for a,b,ref in zip(i,j,read(path),strict=True):
                assert int(ref["commands"][t["step"][a]])==b
                restored[offset+a,b]=ref["actual_return"]
            offset+=len(t["r"])
    assert offset==len(restored) and not ((restored>0)&(z["rewards"]<=0)).any()
    single=restored.amax(1)>0
    assert int(single.sum())==q["counts"]["retained"]
    opts.update(solo=np.flatnonzero(single.numpy()),initial=np.flatnonzero((single&(z["step"]==0)).numpy()),later=np.flatnonzero((single&(z["step"]>0)).numpy()))
    assert len(opts["initial"])+len(opts["later"])==len(opts["solo"]) and all(len(opts[k])>0 for k in ARMS)
    return z,dict(z,rewards=restored,rescue=single),opts

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z,one,opts=load()
    t=labels(one)
    assert torch.allclose(t.sum(1),torch.ones(len(t)))
    streams={k:np.random.default_rng(SEED) for k in ARMS}
    for _ in range(512):
        draws=[sample(streams[k],opts,k) for k in ARMS]
        assert all(np.array_equal(a[:92],draws[0][:92]) and z["rescue"][a[-4:]].all() for a in draws)
        assert all(one["rescue"][a[-4:]].all() for a in draws[1:])
    with restrict(),patch.object(window,"COLUMNS",COLUMNS):
        net=fresh(z["head"])
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        idx=draws[1]
        q=net.head(z["head"][idx])
        assert torch.allclose(q,z["q"][idx],atol=2.e-5)
        head.objective(q,t[idx]).backward()
        opt.step()
        changed=window.diff(state(SOURCE),net.state_dict())
        assert 0<changed<=4864
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),matched=512*92,changed=changed,pools={k:len(opts[k]) for k in ARMS}))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z,one,opts=load()
    t,u=labels(z).cuda(),labels(one).cuda()
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with patch.object(window,"COLUMNS",COLUMNS):
            s=head.train(arm,step,z if arm=="all" else one,x,opts,[t if arm=="all" else u])
            folder=OUT/arm/str(step)
            changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        with torch.no_grad():pred=policy(folder/"weights.pt","cuda").head(x).argmax(1).cpu()
        switched=(z["won"]>0)&(pred!=z["action"])
        fixed=one["rescue"]&(one["rewards"][torch.arange(len(x)),pred]>0)
        if arm=="all":
            ref=HERE/"tiers46"/"all"/str(step)
            before=state(ref)
            delta=max(float((value-before[key]).abs().max()) for key,value in state(folder).items())
            course.register(folder/"replication.json",dict(max_abs=delta,exact=delta==0,
                reference=digest(ref/"weights.pt"),reference_dev=read(ref/"summary.json")["dev"],new_dev=s["dev"]))
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            corrected=int(fixed.sum()),corrected_tasks=len(torch.unique(z["index"][fixed])),first_corrected=int((fixed&(z["step"]==0)).sum()),
                            changed_won_states=int(switched.sum()),changed_won_tasks=len(torch.unique(z["index"][switched])),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'single46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"tiers46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("single46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
