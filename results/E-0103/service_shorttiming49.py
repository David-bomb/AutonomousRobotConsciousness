"""Влияет ли обучение поздней развилке до первого появления станции в окне."""
from collections import Counter
import random
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_short_choices import OUT as BANK,checked,SOURCE as ACTOR
from service_short_reference import SHORT,BASE
import service_guard49 as guard
import service_skillshift48 as core
import service_lessonclean49 as lesson
import service_shortturn49 as parent
from service_detour48 import gap

OUT=HERE/"shorttiming49"
PREVIOUS="shortturn49"
COLUMNS={"distance":[548,550],"turn":list(range(615,623)),
         "combined":[*range(544,552),*range(615,623)],"local":list(range(544,627))}
VARIANTS=("before","seen","paired")
ARMS={layer+mode:(layer,mode) for layer in COLUMNS for mode in VARIANTS}
SELECTION_SEED=SEED+224


def register():
    source=HERE/PREVIOUS
    prior=course.phase_sources(source/"registration.json")
    assert prior["driver"]==digest(HERE/"service_shortturn49.py")
    assert all(digest(HERE/k)==h for k,h in prior["code"].items())
    assert prior["weights"]==digest(ACTOR/"weights.pt") and prior["steps"]==list(parent.STEPS)
    assert prior["train"]==digest(FOLDER/"train.json") and prior["held"]==digest(FOLDER/"probe.json")
    assert prior["skills_val"]==digest(core.SKILLS/"validation.json")
    assert prior["observations"]==guard.manifest()
    assert all(prior["earlier"][m]==digest(BANK/m/"result.json")for m in ("short","long"))
    code=dict(prior["code"])
    for f in ("service_shortturn49.py","service_short_timing.py"):code[f]=digest(HERE/f)
    spec=dict(prior,driver=digest(Path(__file__)),code=code,timing=digest(BANK/"timing.json"),
        prior=digest(source/"registration.json"),selection=digest(OUT/"selection.json"),seed_selection=SELECTION_SEED,
        variants=VARIANTS,layers=COLUMNS,arms=ARMS,
        design="Phase 223 controls and objective. Only selected non-initial mandatory training interventions "
        "in the short bank. Split by first appearance of any service through the current window. Pair counts "
        "within each topology and length band, sample without replacement. Before only, after appearance only, "
        "or all selected pairs. Compare changing only distance columns, only the previous direction, combined "
        "with coordinates and indicators, or the full local inputs. No new inputs. Identical retention, "
        "native GRPO continuation and nomination rules as phase 223.")
    course.register(OUT/"registration.json",spec)


def masks_for(known):
    flag=known["change"]>0
    eligible=flag&(known["step"]>0)&(known["group"]<4)
    seen=known["seen"]>0
    group=known["group"]*10+known["band"]
    assert int(eligible.sum())==100 and int((eligible&seen).sum())==53
    assert (known["head"][eligible][:,[549,551]]==1).all()
    rng=random.Random(SELECTION_SEED)
    pre=torch.zeros_like(flag)
    post=torch.zeros_like(flag)
    for k in sorted(group[eligible].unique().tolist()):
        g=eligible&(group==k)
        c=[torch.where(g&v)[0].tolist()for v in (~seen,seen)]
        n=min(map(len,c))
        if n:
            for choices,mask in zip(c,[pre,post],strict=True):
                mask[rng.sample(choices,n)]=True
    assert not (pre&post).any()and not (pre&seen).any() and not(post&~seen).any()
    assert Counter(group[pre].tolist())==Counter(group[post].tolist()) and int(pre.sum())>25
    assert torch.equal((pre|post)&~eligible,torch.zeros_like(pre))
    masks=dict(before=pre,seen=post,paired=pre|post)
    timing=read(BANK/"timing.json")
    assert timing["code"]==digest(HERE/"service_short_timing.py") and timing["actor"]==digest(ACTOR/"weights.pt")
    tasks={u["index"]:u for u in timing["banks"]["short"]["records"]}
    rows={}
    for mode,mask in masks.items():
        rec=[]
        for j in torch.where(mask)[0].tolist():
            i,step=int(known["index"][j]),int(known["step"][j])
            t=tasks[i]
            assert t["selected"]==step and step>0
            assert bool(seen[j])==(t["first_sighting"]is not None and t["first_sighting"]<=step)
            rec.append([i,step,int(seen[j]),int(group[j])])
        assert len({k[0]for k in rec})==len(rec)
        rows[mode]=rec
    course.register(OUT/"selection.json",dict(train_index_step_seen_group=rows,seed=SELECTION_SEED,
        counts={mode:{str(k):n for k,n in Counter(group[mask].tolist()).items()}for mode,mask in masks.items()}))
    return masks


def data(device):
    left,right=checked("long"),checked("short")
    short=masks_for(right)
    def both(key):
        return torch.cat((left[key],right[key]))
    change=both("change")>0
    masks={key:torch.cat((torch.zeros_like(left["change"],dtype=torch.bool),v)) for key,v in short.items()}
    control,_,_,actions=guard.train_set(device)
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    x=both("head")
    size=len(x)
    joined=torch.cat([x.to(device),control])
    labels=torch.cat([both("action").to(device),actions])
    h=net.head[0](joined)
    w=net.head[2].weight
    bias=net.head[2].bias
    q=net.head(joined)
    ok=q.argmax(1)==labels
    assert ok[size:].all() and len(control)==20379 and torch.equal(~ok[:size].cpu(),change)
    target=torch.where(ok,(gap(q,labels)*.5).clamp(min=0.,max=.05),parent.MARGIN)
    mass={}
    summary={}
    good=(~change).float()
    for key,mask in masks.items():
        assert not (mask&~change).any() and int(good.sum())==16814
        mass[key]=(mask.float()/mask.sum()+parent.PRESERVE[0]*good/good.sum()).to(device)
        summary[key]=dict(tasks=int(mask.sum()),initial=0,retained=int(good.sum()),native=len(control))
    return dict(x=joined,q=q,a=labels,h=h,w=w,b=bias,target=target,matched=ok,size=size,
        mass=mass,summary=summary,inputs={k:joined[:,cols]for k,cols in COLUMNS.items()})


if __name__=="__main__":
    with patch.multiple(parent,OUT=OUT,PREVIOUS=PREVIOUS,COLUMNS=COLUMNS,ARMS=ARMS,VARIANTS=VARIANTS,
            register=register,data=data),patch.object(lesson,"COLUMNS",COLUMNS):
        if sys.argv[1:]==["--check"]:parent.check()
        elif not sys.argv[1:]:
            with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=parent.nominate):core.main()
        else:raise SystemExit("Use --check or no arguments")
