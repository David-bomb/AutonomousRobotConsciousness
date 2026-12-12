"""Парное продолжение из одних весов, моментов Adam и состояния сборщика при 34/100."""
from copy import deepcopy
import json
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import torch

from archive_achieved_peak import BRANCH, OUT, PARENT
from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import fit_pooled
from protocol import DEV, HERE, SEED, course, digest, read
from retry_course import RetrySchedule

RATES={"control":.000025,"half":.0000125,"quarter":.00000625}
BUDGETS=(131072,262144,524288,1048576)
ORIGIN="achieved34-adam"


def register():
    closed=read(OUT/"parent-registration.json")
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["all_records_equal"] and proof["weights"]==closed["weights"] and proof["bank"]==digest(DEV)
    spec=dict(driver=digest(Path(__file__)),parent=digest(OUT/"parent-registration.json"),proof=digest(PARENT/"dev-native-cpu-replay.json"),
              seed=SEED,device="cuda",rates=RATES,budgets=BUDGETS,common=digest(HERE/"pooled_groups.py"),
              design="Continue the original online GRPO from 65550 native commands, with identical frozen weights, Adam moments, curriculum position, roll-out and minibatch RNG. Compare unchanged, half and quarter learning rates. Original-rate control reuses and continues its actual source branch. Changed-rate branches count only their newly generated physical commands and Adam calls, omitting all parent costs. Compare each at total target minus the archived command offset. First 16 starts and all 64 native action tapes must match before the first changed update.",
              extend="Run all three to cumulative 131072 and 262144. Continue the stronger slower rate and the control to 524288. Continue both to 1048576 when either retains 34 by 524288 or reaches 36 at any earlier branch point. If a slow rate beats the same-budget original and exceeds its 34 parent, repeat the slow rate and original from the same weights and Adam moments on a new seed with fresh sampler through the winning budget. Stop on independently reproduced dev >=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def rows_after(path,skip,n):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in islice(file,skip,skip+n)]


def check_prefix():
    reg=register()
    archive=read(OUT/"parent-registration.json")
    ck=torch.load(OUT/"parent-state.pt",map_location="cpu",weights_only=False)
    assert digest(OUT/"parent-state.pt")==archive["checkpoint"] and digest(OUT/"parent-groups.jsonl")==archive["prefix"]
    tape=rows_after(BRANCH/"groups.jsonl",ck["groups"],16)
    assert len(tape)==16 and ck["commands"]==65550 and ck["updates"]==892 and ck["groups"]==446
    scheduler=deepcopy(ck["schedule"])
    cfg=read(PARENT/"summary.json")["config"]
    scheduler.begin_block(cfg)
    for r in tape:
        task,kind=scheduler.next()
        assert (task,kind)==(r["task"],r["kind"])
        if r["wins"]<len(r["rides"]): scheduler.weak.add(task)
    course.register(OUT/"check.json",dict(driver=reg["driver"],tape=digest(OUT/"parent-groups.jsonl"),groups=16,
                    next_task_ids=[r["task"] for r in tape],commands=sum(x["steps"] for r in tape for x in r["rides"])))


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert (HERE/"achieved-elite/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    ck=torch.load(OUT/"parent-state.pt",map_location="cpu",weights_only=False)
    base_cfg=read(PARENT/"summary.json")["config"]
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    native_init=measure.initialize
    nominated=read(HERE/"achieved-elite/nominations.json")["nominees"][base_cfg["origin"]]
    donor=HERE/"achieved-elite"/nominated["arm"]/"models/warm"/str(nominated["step"])/"weights.pt"
    assert digest(donor)==base_cfg["source_weights"]
    outcomes=[]
    def point(arm,seed,total):
        original=(arm=="control" and seed==SEED)
        amount=total if original else total-ck["commands"]
        cfg=dict(base_cfg,budget=amount) if original else dict(base_cfg,budget=amount,origin=ORIGIN,seed=seed,
             course="peak-rate-"+arm,learning_rate=RATES[arm],source_weights=read(OUT/"parent-registration.json")["weights"])
        def initialize(origin,requested_seed):
            learner=native_init("grpo",requested_seed)
            if original:
                learner.net.load_state_dict(torch.load(donor,map_location="cuda",weights_only=True)["state"])
            else:
                assert origin==ORIGIN
                learner.net.load_state_dict(ck["net"])
                learner.optim.load_state_dict(deepcopy(ck["adam"]))
                if requested_seed==SEED:
                    learner.rng.setstate(ck["rng"])
                    torch.set_rng_state(ck["cpu"])
                    torch.cuda.set_rng_state(ck["cuda"])
            for group in learner.optim.param_groups: group["lr"]=RATES[arm]
            return learner
        def schedule(pools,s):
            return deepcopy(ck["schedule"]) if not original and s==SEED else RetrySchedule(pools,s)
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            result=night.run(cfg,bank,rows,schedule)
        if not original:
            assert read(HERE/"baselines"/f"{ORIGIN}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
            if seed==SEED:
                first=rows_after(HERE/"runs"/night.key(cfg)/"groups.jsonl",0,16)
                ref=rows_after(BRANCH/"groups.jsonl",ck["groups"],16)
                assert [r["rides"] for r in first]==[r["rides"] for r in ref]
        v=dict(arm=arm,seed=seed,total=total,config=cfg,dev=result["dev"],stage=result["stage"],bumps=result["bumps"],
               new_commands=result["commands"]-(ck["commands"] if original else 0),
               new_adam=result["updates"]-(ck["updates"] if original else 0),weights=result["weights"])
        outcomes.append(v)
        if result["dev"]>=50: night.verify_candidate(cfg,result)
        publish()
        return v
    def stopped(): return (HERE/"verified-target.json").exists()
    def rank(v): return v["dev"],v["stage"],-v["bumps"],-v["total"]
    for b in BUDGETS[:2]:
        for arm in RATES:
            point(arm,SEED,b)
            if stopped(): return
    best=max((r for r in outcomes if r["arm"]!="control" and r["total"]==BUDGETS[1]),key=rank)["arm"]
    for b in BUDGETS[2:]:
        if b==BUDGETS[-1] and not (any(r["dev"]>=36 for r in outcomes) or any(r["dev"]>=34 and r["total"]==BUDGETS[2] for r in outcomes)): break
        for arm in ("control",best):
            point(arm,SEED,b)
            if stopped(): return
    controls={v["total"]:v["dev"] for v in outcomes if v["arm"]=="control"}
    winners=[v for v in outcomes if v["arm"]!="control" and v["dev"]>max(34,controls[v["total"]])]
    if winners:
        winner=max(winners,key=rank)
        for b in BUDGETS:
            for a in ("control",winner["arm"]):
                point(a,SEED+1,b)
                if stopped(): return
            if b==winner["total"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    elif sys.argv[1:]==["--check"]: check_prefix()
    else: main()
