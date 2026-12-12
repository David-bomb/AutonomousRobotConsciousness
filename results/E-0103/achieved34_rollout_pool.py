"""Сколько поездок с одной карты нужно GRPO при равном числе траекторий и обновлений."""
from collections import Counter
import json
from pathlib import Path
import pickle
import random
from unittest.mock import patch

import torch

from achieved34_train import OUT as CAL
from achieved_inventory import OUT as REACHED
from archive_achieved_peak import PARENT
from family_report import publish
from frontier_data import FOLDER
import leader_family
import measure
import night
from objectives import advantages, token_loss
from pooled_groups import fit_pooled, partition
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"achieved34-rollout"
WARM="achieved34-rollouts"
CELLS=((4,16),(8,8),(16,4),(32,2),(16,1),(32,1))
SHORT=(32768,131072)
LONG=(262144,524288)


class NewFrontier(leader_family.NativeFamilySchedule):
    def __init__(self,pools,seed):
        with patch.object(leader_family,"OUT",OUT):
            super().__init__(pools,seed)

    def begin_block(self,cfg):
        super().begin_block(dict(cfg,course=leader_family.FRONT))


def register():
    spec=dict(driver=digest(Path(__file__)),new_source=digest(CAL/"registration.json"),donor=digest(PARENT/"weights.pt"),
              schedule=digest(HERE/"leader_family.py"),fit=digest(HERE/"pooled_groups.py"),old_check=digest(HERE/"pooled-groups/check.json"),
              seed=SEED,device="cuda",cells=CELLS,budgets=SHORT,long=LONG,lr=.000025,T=.25,
              design="Same directed native frontier calibrated with the true online34 donor. Compare G=4,8,16,32 independent episodes from a single training start. Collect 64 trajectories per frozen policy block from 16,8,4,2 distinct starts respectively. For G=16 and 32 include one-start controls with exactly the same optimizer accounting. Standard advantages within EACH actual G-sized start; pooled token minibatches preserve equal total weight per full trajectory. Two epochs and exactly two Adam steps per four trajectories at all G, including partial end blocks. Do not compare the groups as if their distinct map counts were equal.",
              schedule_rule="Require at least forty native starts where greedy failed and a fresh sampled rollout completed, across at least four families. Four such starts, two uniform native, two physically attained goals, one earlier skill, one failure retry per ten. No gradients on held geometries. Frozen unmodified greedy dev every budget.",
              extend="Run six warm cells at both short budgets. Select best of the four 64-trajectory cells at 131072. Continue it, its matching one-start control when registered, and baseline G4x16 to 262144. Extend those to 524288 if any retains 34 by 262144. Train selected configuration and G4x16 from scratch at short budgets. If a warm pooled winner exceeds parent 34, confirm winner and G4x16 (G16x4 when winner is G4x16) on next seed through the winner's best budget.")
    course.register(OUT/"registration.json",spec)
    return spec


def bank():
    b=read(HERE/"train-pools.json")
    b.update(read(FOLDER/"train.json"))
    b.update({"goal-"+k:v for k,v in read(REACHED/"train.json").items()})
    return b


def check():
    spec=register()
    raw=read(CAL/"result.json")
    labels={}
    counts=Counter()
    families=set()
    for tid,tag in raw["labels"].items():
        kind="greedy-finish" if tag["greedy"] else "recoverable" if tag["sampled_wins"] else "no-finish"
        labels[tid]=dict(kind=kind,**tag)
        counts[kind]+=1
        if kind=="recoverable": families.add(tag["family"])
    eligible=counts["recoverable"]>=40 and len(families)>=4
    course.register(OUT/"calibration-result.json",dict(source=digest(CAL/"result.json"),labels=labels,counts=counts,eligible=eligible))
    if not eligible: return
    sched=NewFrontier(bank(),SEED)
    sched.begin_block({})
    starts=Counter()
    for i in range(1200):
        if i==600: restored=pickle.loads(pickle.dumps(sched))
        t,k=sched.next()
        if i>=600: assert (t,k)==restored.next()
        starts[k]+=1
        if k=="recoverable": assert labels[t]["kind"]==k
        if i%4==0:
            sched.weak.add(t)
            if i>=600: restored.weak.add(t)
    rng=random.Random(SEED)
    errors={}
    for g,starts_per in CELLS:
        e=0.
        for nstarts in sorted(set((1,starts_per))):
            n=g*nstarts
            adv=[]
            for j in range(nstarts):
                returns=[0. if (a+j)%5<2 else rng.uniform(.85,1.) for a in range(g)]
                adv.extend(advantages(returns,"grpo","",{}))
            paths=[[rng.uniform(-1,1) for _ in range(rng.randint(1,12))] for i in range(n)]
            bins=partition(paths,random.Random(SEED),n//4)
            x=torch.tensor(.21,dtype=torch.float64,requires_grad=True)
            def value(idx,pooled):
                feat=x.new_tensor([paths[i][k] for i,k in idx])
                a=x.new_tensor([adv[i] for i,k in idx])
                w=x.new_tensor([(n//4 if pooled else 1)*len(idx)/(n*len(paths[i])) for i,k in idx])
                return token_loss("grpo",x*feat,torch.zeros_like(feat),a,w,1.)[0]
            direct=value([(i,k) for i in range(n) for k in range(len(paths[i]))],False)
            estimate=sum(value(idx,True) for idx in bins)/len(bins)
            d1,=torch.autograd.grad(direct,x)
            d2,=torch.autograd.grad(estimate,x)
            e=max(e,abs(float(direct.detach()-estimate.detach())),abs(float(d1-d2)))
        assert e<1e-12
        errors[f"{g}x{starts_per}"]=e
    course.register(OUT/"check.json",dict(driver=spec["driver"],input=digest(OUT/"calibration-result.json"),counts=counts,
                                         families=len(families),schedule=starts,resumed_starts=600,loss_gradient_errors=errors))
    print("New native rollout matrix",counts,errors,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    calibration=read(OUT/"calibration-result.json")
    if not calibration["eligible"]:
        course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),reason="Too few recoverable original training maps"))
        return
    assert torch.cuda.is_available() and read(OUT/"check.json")["driver"]==spec["driver"]
    pool=bank()
    rows={r["task_id"]:r for group in pool.values() for r in group}
    initial=measure.initialize
    def initialize(origin,seed):
        learner=initial("scratch" if origin=="scratch" else "grpo",seed)
        if origin!= "scratch":
            assert origin==WARM
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=spec["lr"]
        return learner
    points={}
    def point(cell,origin,seed,b):
        g,starts=cell
        key=(g,starts,origin,seed,b)
        if key in points: return points[key]
        cfg=dict(method="grpo",group=g,origin=origin,course=f"native-rollout-{starts}-starts",seed=seed,budget=b,
                 starts_per_batch=starts,learning_rate=spec["lr"],family_bank=digest(FOLDER/"train.json"),
                 achieved_bank=digest(REACHED/"train.json"),frontier=digest(OUT/"calibration-result.json"))
        def fit(learner,paths,adv,method):
            assert 0<len(paths)<=64 and len(paths)%g==0
            assert all(abs(sum(adv[j:j+g]))<1e-6 for j in range(0,len(paths),g))
            stats=fit_pooled(learner,paths,adv,method)
            assert len(stats)==len(paths)//2
            return stats
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit):
            r=night.run(cfg,pool,rows,NewFrontier)
        assert r["updates"]==r["groups"]*g//2
        if origin==WARM: assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        tasks=set()
        spread=0
        with (HERE/"runs"/night.key(cfg)/"groups.jsonl").open(encoding="utf-8") as file:
            for j,line in enumerate(file,1):
                group=json.loads(line)
                tasks.add(group["task"])
                spread+=group["varying"]
                if j==r["groups"]: break
        points[key]=dict(G=g,starts=starts,origin=origin,seed=seed,budget=b,dev=r["dev"],stage=r["stage"],bumps=r["bumps"],
                         weights=r["weights"],commands=r["commands"],updates=r["updates"],groups=r["groups"],tasks=len(tasks),varying_groups=spread)
        if r["dev"]>=50: night.verify_candidate(cfg,r)
        publish()
        return points[key]
    stopped=lambda:(HERE/"verified-target.json").exists()
    rank=lambda r:(r["dev"],r["stage"],-r["bumps"],-r["budget"])
    for b in SHORT:
        for cell in CELLS:
            point(cell,WARM,SEED,b)
            if stopped(): return
    big=CELLS[:4]
    best=max((points[(*c,WARM,SEED,SHORT[-1])] for c in big),key=rank)
    cell=best["G"],best["starts"]
    extend=list(dict.fromkeys([cell,big[0]]+([(cell[0],1)] if (cell[0],1) in CELLS else [])))
    for b in LONG:
        if b==LONG[-1] and max(points[(*c,WARM,SEED,LONG[0])]["dev"] for c in extend)<34: break
        for c in extend:
            point(c,WARM,SEED,b)
            if stopped(): return
    for b in SHORT:
        for c in dict.fromkeys((cell,big[0])):
            point(c,"scratch",SEED,b)
            if stopped(): return
    top=max((r for r in points.values() if r["origin"]==WARM and r["G"]*r["starts"]==64),key=rank)
    if top["dev"]>34:
        candidate=top["G"],top["starts"]
        for b in SHORT+LONG:
            for c in (candidate,big[0] if candidate!=big[0] else big[2]):
                point(c,WARM,SEED+1,b)
                if stopped(): return
            if b==top["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(points.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    elif sys.argv[1:]==["--check"]:
        from achieved34_rollout_pool import check as verify
        verify()
    else:
        from achieved34_rollout_pool import main as execute
        execute()
