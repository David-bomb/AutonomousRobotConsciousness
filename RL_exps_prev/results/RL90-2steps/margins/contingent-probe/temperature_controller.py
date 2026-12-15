"""Fixed second-action policies for the previously registered two-turn probe."""
import importlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DIPLOM = Path(os.environ.get("DIPLOM_ROOT", "C:/Users/David/University/Diplom"))
sys.path.insert(0, str(DIPLOM))
parent = importlib.import_module("results.RL90-2steps.transfer.topology.selected.topology")
common = importlib.import_module("results.RL90-2steps.transfer.topology.selected.common")
np = common.np
MODES = {k + "-" + suffix: (base, column)
         for k, base in (("plan", "probePlanRisk"), ("adapt", "probeAdapt"))
         for suffix, column in (("old", None), ("distance", 0), ("window", 1))}


def second_values(view, previous):
    native = str(HERE / "contingent.dll")
    prior = str(HERE / "maps.bin")
    sample = parent.conditional(view, previous, prior=prior, native=native)
    if sample is None:
        return None
    lib = parent.engine(prior, native)
    old = np.empty((3, 8, 7))
    grouped = np.empty_like(old)
    for func, out in ((lib.probe_readout, old), (lib.contingent_readout, grouped)):
        func.argtypes = [parent.FLOAT]
        func.restype = None
        func(out)
    return sample, old, grouped


def scores_with(view, previous, base_scores, data, mode):
    if data is None:
        return base_scores
    policy, index = MODES[mode]
    sample, old, grouped = data
    values = old
    if index is not None:
        values = old.copy()
        values[:, :, 3] = grouped[:, :, index]
    return parent.adjustment(view, base_scores, (sample, values), policy, previous)


class Controller:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.policy = common.base()
        self.reset()

    def reset(self):
        self.previous = (None, None)

    def scores(self, view, previous=None):
        if previous is None:
            previous = self.previous if view.last_move else (None, None)
            self.previous = view.fuel_distance, view.repair_distance
        q = np.asarray(self.policy.scores(view, previous))
        return scores_with(view, previous, q, second_values(view, previous), self.mode)


def load(mode="plan-window"):
    return Controller(mode)
