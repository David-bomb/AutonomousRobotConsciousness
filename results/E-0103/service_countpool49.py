"""Сопоставимое обучение GRPO. Одинаковое число стартов и вызовов Adam для G4, G16, G32."""
import json
from pathlib import Path
import time
import torch

import night
from protocol import HERE,course,digest,save
from measure import event
from objectives import accepted,advantages
from pooled_groups import WIDTH, fit_equal_groups, logps
from service_wakeonline48 import update as apply_update

def fit_groups(learner,paths,adv,method,width):
    return fit_equal_groups(learner, paths, adv, method, width, apply_update, logps)


def snapshot(parent,config,n):
    # The folder identifier remains the number of physical commands actually reached.
    cfg=dict(config,budget=n)
    checked=night.check_config(parent,cfg)
    return parent/str(n),checked

def run_locked(cfg,pools,rows,schedule_type):
    """Call via night.run for the normal single-branch lock."""
    assert "budget" not in cfg and cfg["starts_per_batch"]==WIDTH and cfg["method"]=="grpo"
    cap=cfg["planned_groups"]
    assert isinstance(cap,int) and cap>0 and cap%WIDTH==0
    if (HERE/"verified-target.json").exists():raise RuntimeError("The dev target has already been verified")
    parent=HERE/"runs"/night.key(cfg)
    plan=parent/f"groups-{cap}.json"
    cached, data = night.group_block(parent, cfg, plan, digest(Path(__file__)))
    if cached is not None:
        return cached
    seed,origin,method=cfg["seed"],cfg["origin"],cfg["method"]
    initial=night.initial_score(origin,seed)
    if initial["weights"] != cfg["source_weights"]:
        raise ValueError("Initial weights differ from the group plan")
    learner=night.initialize(origin,seed)
    checkpoint=parent/"state.pt"
    tape=parent/"groups.jsonl"
    scheduler,history,groups,elapsed=night.restore_training(learner,data,tape,schedule_type,pools,seed)
    if hasattr(scheduler,"begin_block"):scheduler.begin_block(cfg)
    scheduler_key=digest(plan)
    calibration=night.training_temperature(learner.net,cfg["temperature"])
    event(parent,"train-start",dict(method=method,origin=origin,commands=learner.commands,group_budget=cap))
    tic=time.monotonic()
    pending=[]
    weights=[]
    try:
        with tape.open("ab")as stream:
            while groups<cap:
                task,kind=scheduler.next()
                paths,records=night.collect(learner,rows[task],cfg["group"])
                rewards=[rec["actual_return"]for rec in records]
                wins=sum(rec["success"]for rec in records)
                if hasattr(scheduler,"observe_group"):scheduler.observe_group(kind,wins,len(records))
                if wins<len(records):scheduler.weak.add(task)
                learner.commands+=sum(map(len,paths))
                groups+=1
                allow=accepted(method,records)
                fit_stats=[]
                assert allow and len(paths)==len(records)==cfg["group"]
                pending.extend(paths)
                weights.extend(advantages(rewards,method,task,history))
                if groups%WIDTH==0:
                    assert len(pending)==WIDTH*cfg["group"]
                    fit_stats=fit_groups(learner,pending,weights,method,cfg["group"])
                    assert len(fit_stats)==2*WIDTH and learner.updates==2*groups
                    pending.clear()
                    weights.clear()
                report=dict(group=groups,task=task,kind=kind,wins=wins,varying=min(rewards)!=max(rewards),accepted=allow,
                    commands=learner.commands,updates=learner.updates,
                    mean_loss=sum(s[0]for s in fit_stats)/len(fit_stats)if fit_stats else None,
                    clip_fraction=sum(s[1]for s in fit_stats)/len(fit_stats)if fit_stats else None,
                    max_grad=max((s[2]for s in fit_stats),default=0.),rides=records)
                stream.write((json.dumps(report,separators=(",",":"))+"\n").encode())
                if pending:continue
                stream.flush()
                night.save_state(checkpoint,learner,scheduler,history,groups,tape,elapsed+time.monotonic()-tic)
                save(parent/"progress.json",dict(commands=learner.commands,updates=learner.updates,groups=groups,
                    device=str(next(learner.net.parameters()).device),peak_bytes=torch.cuda.max_memory_allocated(),
                    seconds=round(elapsed+time.monotonic()-tic,2),budget=learner.commands,planned_groups=cap))
    finally:
        if calibration:calibration.remove()
    assert groups==cap and not pending and not weights and digest(plan)==scheduler_key
    assert learner.updates==2*cap
    target,final=snapshot(parent,cfg,learner.commands)
    manifest=dict(config=final,initial=initial["weights"],registration=digest(HERE/"registration.json"),schedule=scheduler_key,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        method_implementation=digest(HERE/"objectives.py"),inputs=cfg["family_bank"])
    course.register(target/"config.json",manifest)
    weights=target/"weights.pt"
    if not weights.exists():course.trainer.freeze(learner.net,weights)
    else:
        saved=torch.load(weights,map_location="cuda",weights_only=True)["state"]
        assert all(torch.equal(value,saved[k])for k,value in learner.net.state_dict().items())
    result=night.measure(learner.net,weights,target)
    result.update(config=final,commands=learner.commands,updates=learner.updates,groups=groups,
        elapsed=round(elapsed+time.monotonic()-tic,2),initial_dev=initial["dev"])
    night.finish_block(target, result)
    event(target,"measured",result)
    return result
