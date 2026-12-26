"""Передать проверенное начальное состояние в обычный онлайн-GRPO из 16 стартов."""
from unittest.mock import patch
import torch

from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, digest, read
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule


def transfer(origin,parent,budgets,seed=SEED):
    summary=read(parent/"summary.json")
    weights=parent/"weights.pt"
    assert digest(weights)==summary["weights"]
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=BANK/"decisions/uniform-diagnostic.json"
    initial=measure.initialize
    def initialize(name,selected_seed):
        assert name==origin
        learner=initial("grpo",selected_seed)
        learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=.000025
        return learner
    outcomes=[]
    for b in budgets:
        cfg=dict(method="grpo",group=4,origin=origin,course="elite-transfer",seed=seed,budget=b,
                 starts_per_batch=WIDTH,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
                 selection_file=decision.name,selection_sha=digest(decision),source_weights=summary["weights"])
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            r=night.run(cfg,bank,rows,RetrySchedule)
        assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(parent/"dev/rides.json")
        outcomes.append(dict(budget=b,dev=r["dev"],stage=r["stage"],commands=r["commands"],updates=r["updates"],weights=r["weights"]))
        if r["dev"]>=50: night.verify_candidate(cfg,r)
        if (HERE/"verified-target.json").exists(): break
    if outcomes:
        publish()
    return outcomes
