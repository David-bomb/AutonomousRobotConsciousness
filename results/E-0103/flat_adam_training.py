"""Сравнить штатный Adam и пропуск шага с точно нулевым градиентом для потерь семейства GRPO."""
from copy import deepcopy
from math import ceil
from pathlib import Path
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import family34_matched as common
from family_report import publish
from flat_adam_exposure import OUT as EXPOSURE
import leader_family as old
import measure
import night
import objectives
from protocol import CFG, HERE, SEED, course, digest, read

OUT = HERE/"flat-adam"


def step_if_nonzero(learner):
    params = list(learner.net.parameters())
    norm = float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    if norm or any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in params):
        learner.optim.step()
        learner.updates += 1
    return norm


def register():
    exposure=read(EXPOSURE/"result.json")
    cells=sorted((int(k.split("-")[1][1:]),k.split("-")[0]) for k in exposure["eligible"])
    assert len(cells)==8
    source,base=common.register()
    spec=dict(driver=digest(Path(__file__)),implementation=digest(HERE/"objectives.py"),observed=digest(EXPOSURE/"result.json"),
              controls=digest(common.OUT/"registration.json"),cells=cells,gpu="cuda",seed=SEED,weights=source["weights"],
              short=old.SHORT,long=old.MID,batch=CFG["batch"],lr=base["lr"],
              design="After family34 controls, re-use exactly its directed native task distribution, one starting map per group, "
              "temperature, two epochs and original GRPO, SAPO, GSPO or DCPO loss/gradient at G16/G32. Change only what Adam "
              "does when the complete currently backpropagated gradient is exactly zero in all parameters: skip optimizer.step, "
              "the moment/step updates and the actual-update counter. Still compute the full original loss/backpropagation, "
              "preserve all random permutations and count every native physical training command. On a nonzero gradient apply "
              "the original clipping and Adam step including every LLDS/SAPO/DCPO term of the registered implementation. "
              "At 65536 compare all eight eligible warm cells to the original same loss/G/seed. Continue best delta at each G "
              "and its control to 131072. Run best short cell against default from scratch to 65536. For any warm cell above "
              "34 and ahead of its same-budget control repeat the best such comparison with seed+1 through peak budget. "
              "Report actual and skipped updates, actual groups/commands, stage and full ordinary native dev.")
    course.register(OUT/"registration.json",spec)
    return spec


def check():
    spec=register()
    torch.manual_seed(82713)
    model=torch.nn.Linear(3,2).double()
    def learner():
        net=deepcopy(model)
        return SimpleNamespace(net=net,optim=torch.optim.Adam(net.parameters(),lr=spec["lr"]),updates=0)
    a,b=learner(),learner()
    for obj,step in ((a,objectives.update),(b,step_if_nonzero)):
        for p in obj.net.parameters(): p.grad=torch.ones_like(p)
        step(obj)
    assert all(torch.equal(x,y) for x,y in zip(a.net.parameters(),b.net.parameters(),strict=True))
    before=[p.detach().clone() for p in a.net.parameters()]
    moment=deepcopy(b.optim.state_dict())
    for obj,step in ((a,objectives.update),(b,step_if_nonzero)):
        for p in obj.net.parameters(): p.grad=torch.zeros_like(p)
        assert step(obj)==0
    motion=max(float((p.detach()-v).abs().max()) for p,v in zip(a.net.parameters(),before,strict=True))
    assert motion>0 and (a.updates,b.updates)==(2,1)
    assert all(torch.equal(p,v) for p,v in zip(b.net.parameters(),before,strict=True))
    for i,vals in moment["state"].items():
        assert all(torch.equal(t,b.optim.state_dict()["state"][i][k]) for k,t in vals.items())
    matched=0
    for g,m in spec["cells"]:
        folder=HERE/"runs"/f"{m}-g{g}-family28-s{SEED}-{old.FRONT}"/str(old.SHORT)
        r=read(folder/"summary.json")
        assert costs(folder,r,spec["batch"])==0
        matched+=r["updates"]
    course.register(OUT/"check.json",dict(code=spec["driver"],toy_nonzero_exact=True,toy_zero_default_motion=motion,
                    toy_skip_preserves_state=True,default_steps=a.updates,skipped_steps=b.updates,checked_default_adam_steps=matched))
    print("Flat Adam matched derivative and state",motion,spec["cells"],flush=True)


def costs(folder,r,batch):
    total=0
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row=json.loads(line)
            assert row["accepted"]
            n=len(row["rides"]) if r["config"]["method"]=="gspo" else sum(x["steps"] for x in row["rides"])
            width=4 if r["config"]["method"]=="gspo" else batch
            total+=2*ceil(n/width)
            if row["group"]==r["groups"]: break
    assert total>=r["updates"]
    return total-r["updates"]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and (common.OUT/"complete.json").exists() and read(OUT/"check.json")["code"]==spec["driver"]
    torch.set_num_threads(1)
    _,base=common.register()
    pool=read(HERE/"train-pools.json")
    pool.update(read(old.FOLDER/"train.json"))
    pool.update({"goal-"+k:v for k,v in read(old.MAPS/"train.json").items()})
    rows={r["task_id"]:r for group in pool.values() for r in group}
    frontier=digest(old.OUT/"calibration-result.json")
    old_init=measure.initialize
    current_update=objectives.update
    results=[]
    def point(g,m,cold,seed,b):
        pair=[]
        for skip in (False,True):
            origin="scratch" if cold else common.WARM
            if skip: origin+="-flat-skip"
            cfg=dict(method=m,group=g,origin=origin,course=old.FRONT,seed=seed,budget=b,learning_rate=spec["lr"],
                     family_bank=base["native"],achieved_bank=base["achieved"],frontier=frontier)
            if skip: cfg["optimizer_variant"]="skip-exactly-zero-gradient"
            def initialize(label,requested_seed):
                assert label==origin
                learner=old_init("scratch" if cold else "grpo",requested_seed)
                if not cold:
                    learner.net.load_state_dict(torch.load(common.PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
                assert not learner.optim.state
                for p in learner.optim.param_groups: p["lr"]=spec["lr"]
                return learner
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(objectives,"update",step_if_nonzero if skip else current_update):
                r=night.run(cfg,pool,rows,old.NativeFamilySchedule)
            assert cfg==r["config"]
            if r["dev"]>=50:
                night.verify_candidate(cfg,r)
                publish()
                return True
            folder=HERE/"runs"/night.key(cfg)/str(b)
            omitted=costs(folder,r,spec["batch"])
            assert skip or omitted==0
            if skip:
                course.register(folder/"flat-step-counts.json",dict(actual=r["updates"],omitted=omitted,weights=r["weights"]))
            pair.append(dict(dev=r["dev"],stage=r["stage"],bumps=r["bumps"],commands=r["commands"],groups=r["groups"],
                             updates=r["updates"],omitted=omitted,weights=r["weights"]))
        results.append(dict(g=g,method=m,cold=cold,seed=seed,budget=b,default=pair[0],skip=pair[1],delta=pair[1]["dev"]-pair[0]["dev"]))
        publish()
        return False
    rank=lambda r:(r["delta"],r["skip"]["dev"],r["skip"]["stage"],-r["skip"]["bumps"],-r["budget"])
    for g,m in spec["cells"]:
        if point(g,m,False,SEED,old.SHORT): return
    short=list(results)
    for g in (16,32):
        best=max((r for r in short if r["g"]==g),key=rank)
        if point(g,best["method"],False,SEED,old.MID): return
    best=max(short,key=rank)
    if point(best["g"],best["method"],True,SEED,old.SHORT): return
    wins=[r for r in results if not r["cold"] and r["delta"]>0 and r["skip"]["dev"]>34]
    if wins:
        best=max(wins,key=rank)
        for b in (old.SHORT,old.MID):
            if point(best["g"],best["method"],False,SEED+1,b): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),comparisons=results))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else: main()
