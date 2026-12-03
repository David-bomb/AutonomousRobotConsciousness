"""Package the two independently frozen pre-service decisions with predetermined precedence."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys


class Solver:
    def __init__(self,root,combined):
        directory=root/"results/RL90-2steps/transfer"
        sys.path[:0]=[str(directory/"first-choice"),str(directory/"topology")]
        first=import_module("first_policy")
        self.first=first
        self.net=first.load((directory/"first-choice/frozen.pt").read_bytes())
        self.top=import_module("primary.topology") if combined else None

    @lru_cache(2048)
    def adjust(self,view,pair):
        if not self.first.active(view):
            return self.first.baseline(view,pair)
        output=self.first.predict(self.net.net,view,pair)
        return self.first.adjusted(view,pair,output,self.net.config)

    def scores(self,view,pair):
        if self.top is not None:
            sample=self.top.prepare(view,pair,"jointPlan")
            if sample is not None:
                base=self.first.baseline(view,pair)
                q=self.top.adjustment(view,base,sample,"jointPlan",pair)
                if int(q.argmax())!=int(base.argmax()):
                    return q
        return self.adjust(view,pair)


class Controller:
    def __init__(self,solver):
        self.solver=solver
        self.previous=None,None

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        self.previous=view.fuel_distance,view.repair_distance
        return self.solver.scores(view,pair)


def load(weights):
    import json
    root=next(p for p in Path(__file__).resolve().parents if (p/"maze/environment.py").is_file())
    return Controller(Solver(root,json.loads(weights)["family"]=="combined"))
