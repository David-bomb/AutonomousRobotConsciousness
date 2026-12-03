"""Frozen wave4 action scores with the registered optimistic feasibility proof."""
import json
from pathlib import Path
import sys

STUDY=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(STUDY/"survey"),str(STUDY/"fuelreturn")]
from fuel_policy import load as load_baseline
from range_shield import filter_scores


class Controller:
    def __init__(self):
        self.base=load_baseline()
        self.previous=None,None

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        q=filter_scores(view,pair,self.base.scores(view,pair))
        self.previous=view.fuel_distance,view.repair_distance
        return q


def load(weights):
    assert json.loads(weights)["name"]=="range-proof"
    return Controller()
