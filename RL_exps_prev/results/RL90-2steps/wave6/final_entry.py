"""Frozen evaluation entrance: two instrument readings persist between real actions."""
import json
import os
from pathlib import Path
import sys

STUDY=Path(__file__).resolve().parent.parent
for name in ("RL90_POSTERIOR","RL90_COUPLED","RL90_FUSION_PATH","RL90_IMAGE_MODEL","RL90_RESCUE","RL90_VECTOR","RL90_PATH_HEAD"):
    os.environ.pop(name,None)
sys.path[:0]=[str(STUDY/"survey"),str(STUDY/"departure"),str(STUDY/"fuelreturn")]


class Controller:
    def __init__(self,descriptor):
        modules={"composed":"composed","opening":"opening_model","switch":"physical_switch",
                 "paired":"counterfactual_actor","grammar":"grammar_policy","advantage":"advantage_update","field":"field_policy"}
        module=__import__(modules[descriptor["family"]]);self.score=module.scores
        self.parameters=module.options()[descriptor["id"]]
        parameters=list(self.parameters) if isinstance(self.parameters,tuple) else self.parameters
        assert parameters==descriptor["parameters"]
        self.previous=(None,None)

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        q,_=self.score(view,pair,self.parameters)
        self.previous=view.fuel_distance,view.repair_distance
        return q


def load(blob):
    return Controller(json.loads(blob))
