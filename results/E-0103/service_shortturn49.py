"""Что меняет обучение на коротком объезде вместо длинного при сходной длине маршрута."""
from collections import Counter
import random
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,state,ONLINE
from service_short_choices import OUT as BANK,checked,SOURCE as ACTOR
from service_short_reference import SHORT,BASE
import service_guard49 as guard
import service_skillshift48 as core
import service_compact48 as compact
import service_head_training as head
from service_detour48 import gap
from service_skills46_training import service
from service_lessonclean49 import parameter,write,quality,predict,COLUMNS,PRESERVE,MARGIN

OUT=HERE/"shortturn49"
PREVIOUS="shortcourse49"
STEPS=(4,16,64)
LR=.00025
VARIANTS=("long","short","matched","later","initial")
ARMS={layer+mode:(layer,mode) for layer in COLUMNS for mode in VARIANTS}


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_short_choices.py","service_short_returns.py","service_short_reference.py",
            "service_lessonclean49.py","service_guard49.py","service_skillshift48.py","service_detour48.py",
            "service_compact48.py","service_post176.py","service_post49.py","service_post48.py","service_skills46_training.py",
            "service_window_training.py","service_head_training.py","service_lesson48.py","own_grpo_transfer.py",
            "pooled_groups.py","objectives.py","night.py")},
        earlier={m:digest(BANK/m/"result.json")for m in ("short","long")},selection=digest(OUT/"selection.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills={k:digest(f/"train.json")for k,f in (("short",SHORT),("long",BASE))},
        skills_val=digest(core.SKILLS/"validation.json"),observations=guard.manifest(),
        variants=VARIANTS,layers=COLUMNS,arms=ARMS,steps=STEPS,lr=LR,margin=MARGIN,preserve=PRESERVE,
        columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same frozen 176 actor, full single-deviation search on 500 native training examples per supplemental "
        "bank, closest feasible logit corrections on mandatory service tasks only. Compare long vs short detour, "
        "a count-matched random short subset by required service topology, and initial vs later short corrections. "
        "Use identical retention terms on the two banks plus the 20379 native train winner decisions for all. "
        "Squared action margin on all local or 20 service input columns, or final projection. Log 4,16,64 steps. "
        "GRPO from every 4-step checkpoint plus best dev/stage at other steps per data variant if at least 49, "
        "direct and all 50+ proposals. Second seed if above 48. Stop only at verified 50.")
    course.register(OUT/"registration.json",spec)


def data(device):
    data={m:checked(m)for m in ("long","short")}
    assert ACTOR==guard.ACTOR
    labels=torch.cat([v["action"]for v in data.values()])
    # Keep one decision per corrected map, without hindsight labels on any other action.
    group=torch.cat([v["group"]for v in data.values()])
    idx=torch.cat([v["index"]for v in data.values()])
    step=torch.cat([v["step"]for v in data.values()])
    change=torch.cat([v["change"]>0 for v in data.values()])
    initial=step==0
    families=torch.arange(len(group))<len(data["long"]["group"])
    used=change&(group<4)
    masks={"long":used&families,"short":used&~families}
    masks["later"]=masks["short"]&~initial
    masks["initial"]=masks["short"]&initial
    matched=torch.zeros_like(change)
    rng=random.Random(SEED+223)
    for k in range(4):
        n=int((masks["long"]&(group==k)).sum())
        choices=torch.where(masks["short"]&(group==k))[0].tolist()
        assert len(choices)>=n
        matched[rng.sample(choices,n)]=True
    masks["matched"]=matched
    assert Counter(group[matched].tolist())==Counter(group[masks["long"]].tolist())
    assert int(masks["short"].sum())==134 and int(masks["later"].sum())==100
    picks={mode:idx[mask].tolist()for mode,mask in masks.items()}
    for key,ids in picks.items():
        assert len(ids)==len(set(ids)) and ids
    course.register(OUT/"selection.json",dict(train_index=picks,seed=SEED+223,
        counts={mode:{str(k):n for k,n in Counter(group[mask].tolist()).items()}for mode,mask in masks.items()}))
    control,_,_,actions=guard.train_set(device)
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    x=torch.cat([v["head"]for v in data.values()])
    size=len(x)
    joined=torch.cat([x.to(device),control])
    labels=torch.cat([labels.to(device),actions])
    h=net.head[0](joined)
    w=net.head[2].weight
    bias=net.head[2].bias
    q=net.head(joined)
    ok=q.argmax(1)==labels
    assert ok[size:].all() and len(control)==20379 and torch.equal(~ok[:size].cpu(),change)
    target=torch.where(ok,(gap(q,labels)*.5).clamp(min=0.,max=.05),MARGIN)
    mass={}
    summary={}
    for key,mask in masks.items():
        good=(~change).float()
        mass[key]=(mask.float()/mask.sum()+PRESERVE[0]*good/good.sum()).to(device)
        summary[key]=dict(tasks=int(mask.sum()),initial=int((mask&initial).sum()),retained=int(good.sum()),native=len(control))
    return dict(x=joined,q=q,a=labels,h=h,w=w,b=bias,target=target,matched=ok,size=size,
        mass=mass,summary=summary,inputs={k:joined[:,cols]for k,cols in COLUMNS.items()if cols})


def loss(z,tag,d):
    layer,mode=ARMS[tag]
    q=predict(z,layer,d)
    terms=(z["target"]-gap(q,z["a"])).relu().square()
    n=z["size"]
    return (terms[:n]*z["mass"][mode]).sum()+PRESERVE[1]*terms[n:].mean()


def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    z=data("cpu")
    from hashlib import sha256
    labels={}
    for x,a in zip(z["x"].numpy(),z["a"].tolist(),strict=True):
        key=sha256(x.tobytes()).digest()
        assert labels.setdefault(key,a)==a
    logs={}
    for arm,(layer,mode) in ARMS.items():
        d=parameter(z,layer).requires_grad_(True)
        v=loss(z,arm,d)
        v.backward()
        assert v>0 and torch.isfinite(d.grad).all() and d.grad.norm()>0
        test=-.001*d.grad/d.grad.norm()
        with torch.no_grad():
            net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
            size=write(net,layer,test)
            assert size>0
            error=(net.head(z["x"])-predict(z,layer,test)).abs().max()
            assert error<2.e-5
            new=loss(z,arm,test)
            assert new<v
        logs[arm]=dict(before=float(v.detach()),after=float(new),norm=float(d.grad.norm()),error=float(error))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),cases=z["summary"],tests=logs,input_count=len(z["a"]),distinct_inputs=len(labels),conflicts=0))
    print("verified",len(logs),z["summary"])


def point(z,arm,n):
    path=OUT/arm/str(n)
    cfg=dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (path/"summary.json").exists():
        return head.cached(path,cfg)
    course.register(path/"config.json",cfg)
    net=policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
    if n:
        layer,mode=ARMS[arm]
        d=parameter(z,layer)
        with patch.object(compact,"OUT",OUT):
            value=compact.fit(arm,path,[d],lambda param:loss(z,arm,param),LR,n)
        count=write(net,layer,d.detach())
        q=net.head(z["x"])
        assert torch.allclose(q,predict(z,layer,d.detach()),atol=2.e-5,rtol=0.) and count>0
        course.register(path/"fit.json",dict(loss=value,changed=count,after=quality(z,q,mode)))
    s=head.evaluate(net,path,cfg)
    if not n:assert read(path/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z=data("cuda")
    assert z["summary"]==read(OUT/"check.json")["cases"]
    rows=[]
    for arm,n in [("direct",0)]+[(tag,k)for k in STEPS for tag in ARMS]:
        s=point(z,arm,n)
        rows.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],**service(OUT/arm/str(n)),
            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    picks=[p for p in rows if p["dev"]>=50]
    for p in rows:
        if p["step"]in (0,4) and p not in picks:picks.append(p)
    for mode in VARIANTS:
        best=max((p for p in rows if p["arm"].endswith(mode)and p["step"]!=4),key=lambda p:(p["dev"],p["stage"],-p["step"]))
        if best["dev"]>=49 and best not in picks:picks.append(best)
    nominees={f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=rows,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):core.main()
    else:raise SystemExit("Use --check or no arguments")
