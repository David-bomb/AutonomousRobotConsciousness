"""Сохранить победы всех ориентаций и сравнить объём учебных поправок."""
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

OUT=HERE/"wide46"
ARMS={"identity":1,"rotate":4,"all":8}
STEPS=(32,128,512)
COLUMNS=list(range(512,627))
ONLINE_COLS=list(range(512,544))
LR=.0001
MARGIN=.04
CUTOFF=.25
SCALE=32.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_memory46_training.py","service_orbit46_views.py","service_preserve46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,batch="all 150261 winning commands and applicable low-gap decisions",margin=MARGIN,cutoff=CUTOFF,scale=SCALE,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same margin objective as phase 114 on first divergence from transferred winning train tapes. Preserve all commands on the 2873 original wins in eight orientations in all arms. Vary orientation of correction targets only: 1,4,8. No greedy sufficiency assumption, each positive target has a physically successful recorded continuation. Update 115 input columns. For online GRPO restrict to the 32 CNN features at agent for all arms as 112. Direct control plus per-arm best by held native40/d32/d16/earlier and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as z:parts.append([torch.tensor(z[k]) for k in ("head","q","r","action","won","g")])
    x,q,r,orig,won,orientation=map(torch.cat,zip(*parts))
    assert x.shape==(151922,627) and torch.equal(q.argmax(1),orig)
    candidate=torch.where(r>0,q,-torch.inf).argmax(1)
    gap=q.amax(1)-q.gather(1,candidate[:,None])[:,0]
    take=(~won)&(gap<=CUTOFF)
    idx=take|won
    a=torch.where(take,candidate,orig)
    m=torch.where(take,MARGIN,torch.clamp(.5*margin(q,a),max=MARGIN))
    weights=r.gather(1,a[:,None])[:,0]*take
    assert (gap[take]>0).all() and (weights[take]>=.85).all()
    assert [int((take&(orientation<t)).sum()) for t in (1,4,8)]==[178,673,1386] and int(won.sum())==150261
    return tuple(v[idx] for v in (x,a,m,weights,won,orientation))

def examples(z,k):
    x,a,m,w,won,g=z
    return x,a,m,w*(g<ARMS[k]),won

def loss(q,a,m,w,anchor,scale):
    return ((m-margin(q,a)).relu().square()*(w+scale*anchor)).sum()/(w>0).sum()

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff),patch.object(prep,"OUT",OUT),patch.object(prep,"ARMS",{k:SCALE for k in ARMS}),patch.object(prep,"LR",LR),patch.object(prep,"loss",loss):
        yield

def check():
    torch.set_num_threads(1)
    z=load()
    x,a,m,w,anchor,g=z
    net=policy(SOURCE/"weights.pt","cpu")
    with torch.no_grad():
        pred=net.head(x)
        assert not ((m-margin(pred,a)>0)&anchor).any()
        assert torch.all(m[~anchor]==MARGIN)
    with restrict(),patch.object(window,"COLUMNS",COLUMNS):
        net=window.limit(net)
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        counts={}
        for arm in ARMS:
            _,_,_,ww,_=examples(z,arm)
            counts[arm]=int((ww>0).sum())
            active=(ww>0)|anchor
            l=loss(pred,a,m,ww,anchor,SCALE)
            assert torch.allclose(l,loss(pred[active],a[active],m[active],ww[active],anchor[active],SCALE),atol=1.e-6)
        sub=torch.cat([torch.where(anchor)[0][:96],torch.where(~anchor)[0][:96]])
        loss(net.head(x[sub]),a[sub],m[sub],w[sub],anchor[sub],SCALE).backward()
        opt.step()
        changed=window.diff(state(SOURCE),net.state_dict())
        assert 0<changed<=14720
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        anchors=int(anchor.sum()),corrections=counts,reference=digest(HERE/"preserve46/check.json")))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z=native.load()
    inputs=tuple(v.cuda() for v in load())
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        ex=examples(inputs,arm if step else "identity")
        with patch.object(window,"COLUMNS",COLUMNS):
            s=prep.train(arm,step,ex)
            folder=OUT/arm/str(step)
            changes=window.diff(state(SOURCE),state(folder))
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
    nominees={f'wide46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"family46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("wide46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
