"""Frozen priority between a first-fuel action and the two-step range probe."""
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import sys


class Policy:
    def __init__(self, root):
        sys.path.insert(0,str(root/"results/RL90-2steps/wave9"))
        from first_combined import Solver
        self.parent = Solver(root,False)
        self.probe = import_module("selected.topology")

    @lru_cache(2048)
    def original(self,v,pair):
        return self.parent.first.baseline(v,pair)

    @lru_cache(2048)
    def probed(self,v,pair):
        base = self.original(v,pair)
        data = self.probe.prepare(v,pair,"probePlanRisk")
        return base if data is None else self.probe.adjustment(v,base,data,"probePlanRisk",pair)

    def scores(self,v,pair,mode):
        if mode == "first":
            return self.parent.adjust(v,pair)
        if mode == "first-then-probe":
            first = self.parent.adjust(v,pair)
            if first.argmax() != self.original(v,pair).argmax():
                return first
        elif mode != "probe":
            raise ValueError(mode)
        return self.probed(v,pair)


@lru_cache(1)
def policy(root):
    return Policy(root)


class Controller:
    def __init__(self, solver, mode):
        self.solver=solver
        self.mode=mode
        self.previous=(None,None)

    def scores(self,v):
        pair = self.previous if v.last_move is not None else (None,None)
        self.previous = v.fuel_distance,v.repair_distance
        return self.solver.scores(v,pair,self.mode)


def load(weights):
    root=next(p for p in Path(__file__).resolve().parents if (p/"maze/environment.py").is_file())
    return Controller(policy(root),json.loads(weights)["family"])
