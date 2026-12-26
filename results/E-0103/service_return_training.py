"""Первая развилка после выхода из тупика. У всех трёх пар равный бюджет подготовки."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as prep
from frontier_data import FOLDER
import iterated_native as base
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course,digest,read
import service_leaf_training as old
from service_leaf_replication import WINNER
from service_leaf_return import OUT as OBS
from transfer_nominees import transfer_nominees

OUT=HERE/"leaf-next"
ARMS=("random","exit","fork")
STEPS=(32,128,512,2048)
ONLINE=(1024,4096)
DIRECT="afterleaf-direct"


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(WINNER/"weights.pt"),
              bank=digest(base.OUT/"data.json"),diagnostic=digest(OBS/"raw/result.json"),train=digest(FOLDER/"train.json"),
              held=digest(FOLDER/"probe.json"),code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","iterated_native.py","service_leaf_training.py",
                 "transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=ARMS,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Start and soft targets from frozen 41. At each step 80 soft targets, eight hard successful commands and four real departures as in phase 82. Final four positions from cases reaching a first fork after a leaf with a successful move and no return to that leaf in the positive train tape. Keep same 169 examples and orientation draws, compare random time on corresponding tape vs exit vs that fork. No change to public observations or inference. Single return-weighted cross entropy. Joint nomination by sum over the three arms on native40, d32, d16, earlier. Include all three at the peak dev/stage/earlier point if different. Direct GRPO from 41 and the same fresh GRPO from nominees. Repeat winning triplet and direct on new online seed through best result if above 41 and direct. Stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


def make(raw,bounds,ids):
    obs=read(OBS/"raw/result.json")["details"]
    leaves,_=old.examples(raw,bounds,ids)
    episodes=[]
    for i,tid in enumerate(ids):
        for v in obs.get(tid,[]):
            if "fork" in v and not v["returned"] and not v["bump"]:
                assert v["fork_degree"]>=3 and v["exit"]<v["fork"]<bounds[8*i+1]-bounds[8*i]
                episodes.append([i,v["exit"],v["fork"]])
    items=np.asarray(episodes)
    assert len(items)==169 and len(set(items[:,0]))==100
    starts=bounds[8*items[:,0,None]+np.arange(8)]
    assert np.isin(starts+items[:,1,None],leaves).all()
    return leaves,items


def draw(rng,opts,bounds,leaves,items,arm):
    idx=old.draw(rng,opts,bounds,leaves,4)
    selected=items[rng.integers(len(items),size=4)]
    parent=8*selected[:,0]+rng.integers(8,size=4)
    time=(rng.random(4)*(bounds[parent+1]-bounds[parent])).astype(np.int64)
    if arm!="random":time=selected[:,1 if arm=="exit" else 2]
    idx[88:92]=bounds[parent]+time
    return idx


def check():
    torch.set_num_threads(1)
    assert read(WINNER/"summary.json")["dev"]==41 and read(WINNER/"dev-native-cpu-replay.json")["weights"]==digest(WINNER/"weights.pt")
    raw,arms,bounds,_,ids=base.load()
    leaves,items=make(raw,bounds,ids)
    gen=[np.random.default_rng(SEED) for a in ARMS]
    seen=set()
    for _ in range(500):
        a,b,c=[draw(g,arms["expanded"],bounds,leaves,items,k) for k,g in zip(ARMS,gen)]
        assert all(np.array_equal(a[:88],x[:88]) and np.array_equal(a[92:],x[92:]) for x in (b,c))
        p,q,t=[np.searchsorted(bounds[1:],x[88:92],side="right") for x in (a,b,c)]
        assert np.array_equal(p,q) and np.array_equal(q,t)
        assert np.isin(b[88:],leaves).all() and (c[88:92]>b[88:92]).all()
        seen.update(map(int,p//8))
    assert len(seen)==100 and read(old.OUT/"check.json")["gradient_max_error"]<1.e-10
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),pairs=48000,changed_slots=2000,
        maps=len(seen),cases=len(items),objective=digest(old.OUT/"check.json")))
    print(read(OUT/"check.json"),flush=True)


def nominate(check):
    raw,arms,bounds,_,ids=base.load()
    leaves,items=make(raw,bounds,ids)
    teacher=old.policy(WINNER/"weights.pt","cuda")
    data=dict(raw,action=np.arange(int(bounds[len(ids)*8]),dtype=np.int64))
    held=read(FOLDER/"probe.json")
    def objective(q,positions,w):
        idx=positions.detach().cpu().numpy()
        with torch.no_grad():
            t=(teacher(*old.inputs(raw,idx[:80],"cuda"))/.25).softmax(1)
            a=torch.as_tensor(raw["action"][idx],device=q.device,dtype=torch.long)
        return old.loss(q,t,a,w)
    results=[]
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            def sample(rng,opts,bounds):
                return draw(rng,opts,bounds,leaves,items,arm)
            with patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",WINNER),patch.object(prep,"draw",sample),patch.object(prep,"objective",objective):
                p=prep.train("warm",step,data,arms["expanded"],bounds,held)
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    def scores(b):
        return tuple(sum(p[k] for p in results if p["step"]==b) for k in ("native","d32","d16"))+(-b,)
    joint=max(STEPS,key=scores)
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))["step"]
    nominees={DIRECT:dict(step=0,weights=digest(WINNER/"weights.pt"))}
    for b in dict.fromkeys((joint,best)):
        for p in results:
            if p["step"]==b:nominees[f'afterleaf-{p["arm"]}-{b}']=p
    course.register(OUT/"nominations.json",dict(points=results,joint=joint,selected_dev=best,nominees=nominees))


def main():
    if old.TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"leaf-replication/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    def parent(p):return OUT/p["arm"]/"models/warm"/str(p["step"]) if p["step"] else WINNER
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None or old.TARGET.exists():return
    control={x["budget"]:x["dev"] for x in outcomes if x["origin"]==DIRECT}
    candidates=[x for x in outcomes if x["dev"]>max(41,control[x["budget"]])]
    repeat={}
    if candidates:
        winner=max(candidates,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        step=nominees[winner["origin"]]["step"]
        for b in ONLINE:
            for tag,p in nominees.items():
                if p["step"] in (0,step):
                    repeat.setdefault(tag,[]).extend(transfer(tag,parent(p),[b],SEED+1))
                    if old.TARGET.exists():return
            if b==winner["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=outcomes,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
