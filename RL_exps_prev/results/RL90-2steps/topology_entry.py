"""Evaluation adapter for the unchanged worker seal and its two real previous readings."""
from importlib import import_module
import os
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent.parent
os.environ["DIPLOM_ROOT"] = str(STUDY.parent.parent)
sys.path.insert(0,str(STUDY/"transfer/topology"))


class Controller:
    def __init__(self, weights):
        self.policy = import_module("primary.topology").load(weights)
        self.previous = None, None

    def scores(self, view):
        previous = self.previous if view.last_move is not None else (None,None)
        result = self.policy.scores(view, previous)
        self.previous = view.fuel_distance, view.repair_distance
        return result


def load(weights):
    return Controller(weights)
