"""GRPO с равным числом обновлений Adam для G4, G16 и G32."""
from functools import partial
from pathlib import Path

from protocol import HERE
from objectives import update
from pooled_groups import WIDTH, fit_equal_groups, logps
from service_by_groups48 import run_groups
from service_wakeonline48 import ThresholdAdam, update as update_thresholds


def apply_update(learner):
    # Only the threshold experiment projects gradients onto its fixed basis.
    if isinstance(learner.optim, ThresholdAdam):
        return update_thresholds(learner)
    return update(learner)


def fit_groups(learner,paths,adv,method,width):
    return fit_equal_groups(learner, paths, adv, method, width, apply_update, logps)


def run_locked(cfg,pools,rows,schedule_type):
    fit=partial(fit_groups,width=cfg["group"])
    return run_groups(cfg,pools,rows,schedule_type,HERE,Path(__file__),WIDTH,fit)
