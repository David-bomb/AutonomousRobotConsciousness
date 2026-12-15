"""Central evaluation interface. The only register is the previous pair of sensor readings."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
class Controller:
    def __init__(self,policy):
        self.policy=policy;self.previous=(None,None)
    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        q=self.policy.scores(view,pair)
        self.previous=(view.fuel_distance,view.repair_distance)
        return q
def load(weights):
    config=json.loads(weights)
    frozen=(HERE/"freeze.json").read_bytes()
    if config.get("freeze")!=sha256(frozen).hexdigest() or config.get("candidate")!=json.loads(frozen)["candidate"]:
        raise ValueError("Weights do not match the frozen origin correction.")
    spec=importlib.util.spec_from_file_location("_registered_inverse_policy",HERE/"inverse_policy.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return Controller(mod.load())
