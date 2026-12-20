"""Вариант night.run_locked с явным бюджетом в полных группах, расходы в физических командах."""
import json
from pathlib import Path
import time
import torch

import night
from protocol import HERE,course,digest
from measure import event
from objectives import accepted,advantages
from llds_batched import fit

def run_locked(cfg,pools,rows,schedule_type):
    return run_groups(cfg,pools,rows,schedule_type,HERE,Path(__file__),1,fit)


def run_groups(cfg,pools,rows,schedule_type,root,driver,starts,fit_batch):
    """Checkpoints are valid only after a full optimizer batch."""
    cap=cfg["planned_groups"]
    if ("budget" in cfg or cfg["starts_per_batch"]!=starts or type(cap)!=int
            or cap<=0 or cap%starts or (starts>1 and cfg["method"]!="grpo")):
        raise ValueError("Invalid group budget or method")
    if (root/"verified-target.json").exists():raise RuntimeError("The dev target has already been verified")
    parent=root/"runs"/night.key(cfg)
    plan=parent/f"groups-{cap}.json"
    cached, data = night.group_block(parent, cfg, plan, driver)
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
    if data is not None and groups==cap:
        night.save_progress(parent,learner,groups,elapsed,cfg,saved=data)
    if hasattr(scheduler,"begin_block"):scheduler.begin_block(cfg)
    scheduler_key=digest(plan)
    calibration=night.training_temperature(learner.net,cfg["temperature"])
    event(parent,"train-start",dict(method=method,origin=origin,commands=learner.commands,group_budget=cap))
    tic=time.monotonic()
    pending,weights=[],[]
    try:
        with tape.open("ab")as stream:
            while groups<cap:
                task,kind=scheduler.next()
                paths,records=night.collect(learner,rows[task],cfg["group"])
                if len(paths)!=cfg["group"] or len(records)!=len(paths):
                    raise ValueError("Incomplete group of rides")
                rewards=[rec["actual_return"]for rec in records]
                wins=sum(rec["success"]for rec in records)
                if hasattr(scheduler,"observe_group"):scheduler.observe_group(kind,wins,len(records))
                if wins<len(records):scheduler.weak.add(task)
                learner.commands+=sum(map(len,paths))
                groups+=1
                allow=accepted(method,records)
                fit_stats=[]
                if allow:
                    pending.extend(paths)
                    weights.extend(advantages(rewards,method,task,history))
                    if groups%starts==0:
                        fit_stats=fit_batch(learner,pending,weights,method)
                        if starts>1 and (len(fit_stats)!=2*starts or learner.updates!=2*groups):
                            raise ValueError("Wrong number of pooled GRPO updates")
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
                night.save_progress(parent,learner,groups,elapsed+time.monotonic()-tic,cfg)
    finally:
        if calibration:calibration.remove()
    if groups!=cap or pending or weights or digest(plan)!=scheduler_key or (starts>1 and learner.updates!=2*cap):
        raise ValueError("Unfinished or changed group plan")
    target=parent/str(learner.commands)
    final=night.check_config(parent,dict(cfg,budget=learner.commands))
    manifest=dict(config=final,initial=initial["weights"],registration=digest(root/"registration.json"),schedule=scheduler_key,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        method_implementation=digest(root/"objectives.py"),inputs=cfg["family_bank"])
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
