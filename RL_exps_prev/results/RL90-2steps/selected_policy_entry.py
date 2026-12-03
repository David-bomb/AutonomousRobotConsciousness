"""Run one fixed residual policy using the ordinary observation and preceding gauges."""
import importlib
import json
from pathlib import Path
import sys

MODULES={"passage":"passage_policy","initial-scenario":"initial_scenarios","lattice":"motif_routes"}
MODULES.update({"decision-tree":"feedback_tree","early-physical":"early_physical_policy"})
MODULES.update({"automaton-tutor":"tutor_student","resource-sensitivity":"resource_sensitivity"})
MODULES["recovery"]="recovery_student"
MODULES["twin-student"]="twin_student"
MODULES["second-leg"]="second_leg"
MODULES["landmark-router"]="landmark_router"
MODULES["fuel-gradient"]="fuel_walk_policy"
MODULES["walk-grammar"]="walk_grammar"
MODULES["budget-risk"]="budget_risk"
MODULES["exit-distribution"]="exit_distribution"
MODULES["first-refuel"]="first_refuel_policy"
MODULES["mixed-budget"]="mixed_budget"
MODULES["capacity-policy"]="capacity_policy"
MODULES["capacity-causal"]="capacity_causal"
MODULES["observable-lookahead"]="observable_policy"
MODULES["early-probe"]="probe_student"
MODULES["density-worlds"]="density_policy"
MODULES["sequential-returns"]="sequential_policy"
MODULES["pocket-policy"]="pocket_policy"
MODULES["early-pocket"]="early_pocket"
MODULES["fuel-repair-bridge"]="fuel_repair_bridge"
MODULES["necessary-order"]="necessary_order"
MODULES["credit-return"]="credit_policy"
MODULES["exit-frontier"]="frontier_return_policy"


class Controller:
    def __init__(self,descriptor):
        folder=Path(__file__).resolve().parents[1]
        sys.path[:0]=[str(folder/x) for x in ("survey","departure","fuelreturn")]
        self.module=importlib.import_module(MODULES[descriptor["family"]])
        self.parameters=self.module.options()[descriptor["id"]]
        assert list(self.parameters)==descriptor["parameters"]
        self.previous=(None,None)

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        self.previous=view.fuel_distance,view.repair_distance
        return self.module.scores(view,pair,self.parameters)[0]


def load(blob):
    return Controller(json.loads(blob))
