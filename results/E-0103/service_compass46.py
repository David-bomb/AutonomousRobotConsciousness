"""Перекосы по направлениям на одинаковых учебных картах в восьми ориентациях."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
import service_preserve46 as prep
from service_preserve46 import margin
import service_memory46_training as native
from service_orbit46_views import OUT as TRIAL,SOURCE
import numpy as np

from service_wide46 import load,loss
from policy_impl import MOVES

OUT=HERE/"compass46"
ARMS={"sw":[6],"northdiag":[4,7],"diagonal":[4,5,6,7],"north":[0]}
STEPS=(16,64,256)
ONLINE_COLS=list(range(512,544))
LR=.0001
SCALE=32.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),output_rows=ARMS,online_columns=ONLINE_COLS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_memory46_training.py","service_orbit46_views.py","service_wide46.py","service_preserve46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch="all 150261 winning commands and applicable low-gap decisions",margin=.04,cutoff=.25,scale=SCALE,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same margin objective and eight orientations as phase 118. Update final weight rows and biases only for specified directions. All anchors retained. Of 1386 verified first divergences, take corrections where initial argmax or training target is in selected rows. During evaluation all 8 actions always compete without modifications. Standard GRPO G4 updates 32 feature columns as in 118, not output rows. Select by held native40/d32/d16/earlier plus separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def restrict_rows(net,rows):
    net.requires_grad_(False)
    def mask(g):
        result=torch.zeros_like(g)
        result[rows]=g[rows]
        return result
    for p in net.head[2].parameters():
        p.requires_grad_(True).register_hook(mask)
    return net

def diff(a,b,rows):
    count=0
    for name,value in a.items():
        w=b[name]
        changed=value!=w
        count+=int(changed.sum())
        if name.startswith("head.2."):changed[rows]=False
        assert not changed.any() and torch.isfinite(w).all()
    assert count<=len(rows)*129
    return count

def examples(z,orig,rows):
    x,a,m,w,won,g=z
    ids=torch.tensor(rows,device=a.device)
    take=torch.isin(a,ids)|torch.isin(orig,ids)
    return x,a,m,w*take,won

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff),patch.object(prep,"OUT",OUT),patch.object(prep,"ARMS",{k:SCALE for k in ARMS}),patch.object(prep,"LR",LR),patch.object(prep,"loss",loss):
        yield

def check():
    torch.set_num_threads(1)
    assert [m.name for m in MOVES]==["NORTH","EAST","SOUTH","WEST","NE","SE","SW","NW"]
    z=load()
    x,a,m,w,anchor,g=z
    net=policy(SOURCE/"weights.pt","cpu")
    with torch.no_grad():orig=net.head(x).argmax(1)
    assert torch.equal(orig[anchor],a[anchor]) and (orig[~anchor]!=a[~anchor]).all()
    sd=state(SOURCE)
    stats={}
    for arm,rows in ARMS.items():
        net=restrict_rows(policy(SOURCE/"weights.pt","cpu"),rows)
        batch=examples(z,orig,rows)
        assert not (batch[3][anchor]>0).any()
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        loss(net.head(x),*batch[1:],SCALE).backward()
        opt.step()
        changed=diff(sd,net.state_dict(),rows)
        assert changed
        stats[arm]=dict(changed=changed,eligible=int((batch[3]>0).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),stats=stats,views=len(x),anchors=int(anchor.sum()),
        candidates=int((~anchor).sum()),directions=[v.name for v in MOVES],original=torch.bincount(orig[~anchor]).tolist(),targets=torch.bincount(a[~anchor]).tolist()))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=native.load()
    inputs=tuple(v.cuda() for v in load())
    with torch.no_grad():orig=policy(SOURCE/"weights.pt","cuda").head(inputs[0]).argmax(1)
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        rows=ARMS.get(arm,[])
        ex=examples(inputs,orig,rows)
        with patch.object(window,"limit",lambda net:restrict_rows(net,rows)):
            s=prep.train(arm,step,ex)
            folder=OUT/arm/str(step)
            changes=diff(state(SOURCE),state(folder),rows)
        assert not step or changes>0
        with torch.no_grad():
            net=policy(folder/"weights.pt","cuda")
            pred=net.head(z["head"].cuda()).argmax(1).cpu()
            p=net.head(inputs[0]).argmax(1)
            fixed_selected=int(((p==ex[1])&(ex[3]>0)).sum())
            shifted=int(((p!=ex[1])&ex[4]).sum())
        switched=(z["won"]>0)&(pred!=z["action"])
        fixed=z["rescue"]&(z["rewards"][torch.arange(len(pred)),pred]>0)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            fixed_selected=fixed_selected,changed_anchors=shifted,corrected_tasks=len(torch.unique(z["index"][fixed])),
                            changed_won_tasks=len(torch.unique(z["index"][switched])),
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'compass46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"conv46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("compass46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
