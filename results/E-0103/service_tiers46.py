"""Сопоставить 3 уровня сложности карт, сохранив одинаковый бюджет обучения на них."""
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

OUT=HERE/"tiers46"
LEVELS={"hard":["mazes","trees","baffles"],"middle":["chambers","caverns","rings","islands"],"easy":["terraces","hubs","estuaries"]}
ARMS=tuple(LEVELS)+("all",)
STEPS=(32,128,512)
ONLINE_COLS=list(range(512,544))
LR=.000025
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_family46.py","service_memory46_training.py","service_orbit46_views.py","service_head_training.py","service_window_returns.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,tiers=LEVELS,beta=BETA,batch=96,anchors=92,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Group by frozen 46 actual train successes in native orientation (out of 96): <24, [24,48), >=48. Each minibatch uses same 92 anchors from all 150261 previous successful train actions. Vary only the source of 4 tilted targets from verified trajectory divergences in eight orientations. All 38 input columns for local walls, F/R and last movement as 117. Cross entropy toward teacher distributions (beta 8 on corrections only). No family input to agent. Fresh online GRPO updates only 32 local CNN columns as 118. Direct control, one per arm by held native40/d32/d16/earlier plus separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    parts=[]
    keys=("head","q","r","action","won","g","step","index")
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as t:parts.append([torch.tensor(t[k]) for k in keys])
    z=dict(zip(keys,map(torch.cat,zip(*parts))))
    z["rewards"]=z.pop("r")
    z["rescue"]=~z["won"]
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in t["name"] for t in rows)
    families=np.array([v["family"] for v in rows])
    assert len(set(families))==10
    fam=families[z["index"].numpy()]
    yes=z["won"]&(z["g"]==0)&(z["step"]==0)
    counts={}
    opts={"anchors":np.flatnonzero(z["won"].numpy()),"all":np.flatnonzero(z["rescue"].numpy())}
    for arm,members in LEVELS.items():
        for key in members:
            assert (families==key).sum()==96
            n=int((fam[yes.numpy()]==key).sum())
            assert ("hard" if n<24 else "middle" if n<48 else "easy")==arm
            counts[key]=n
        opts[arm]=np.flatnonzero(z["rescue"].numpy()&np.isin(fam,members))
    assert np.array_equal(np.sort(np.concatenate([opts[k] for k in LEVELS])),opts["all"])
    assert len(opts["anchors"])==150261 and len(opts["all"])==1661
    assert torch.equal(z["q"].argmax(1),z["action"]) and torch.equal(z["rescue"],z["rewards"].amax(1)>0)
    return z,opts,counts

def sample(rng,opts,arm):
    # Draw quantiles for the variable pool to keep anchors identical across arms.
    ix=rng.choice(opts["anchors"],92)
    return np.r_[ix,opts[arm][(rng.random(4)*len(opts[arm])).astype(int)]]

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z,opts,counts=load()
    t=labels(z)
    assert torch.allclose(t.sum(1),torch.ones(len(t)))
    streams={k:np.random.default_rng(SEED) for k in ARMS}
    for _ in range(512):
        draws=[sample(streams[k],opts,k) for k in ARMS]
        assert all(np.array_equal(a[:92],draws[0][:92]) and z["rescue"][a[-4:]].all() for a in draws)
    with restrict(),patch.object(window,"COLUMNS",COLUMNS):
        net=fresh(z["head"])
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        idx=draws[0]
        q=net.head(z["head"][idx])
        assert torch.allclose(q,z["q"][idx],atol=2.e-5)
        head.objective(q,t[idx]).backward()
        opt.step()
        changed=window.diff(state(SOURCE),net.state_dict())
        assert 0<changed<=4864
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),matched=512*92,train_successes=counts,changed=changed,pools={k:len(v) for k,v in opts.items()}))
    print(read(OUT/"check.json"),flush=True)

def nominate():
    z,opts,_=load()
    t=labels(z).cuda()
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with patch.object(window,"COLUMNS",COLUMNS):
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
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'tiers46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"compass46/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("tiers46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
