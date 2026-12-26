"""Eight scores from the sealed wave9 parent, current observation, and previous F/R readings."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType
HERE=Path(__file__).resolve().parent
class Controller:
    def __init__(self,candidate,package):
        if candidate.split("-")[0] not in ("inv","rank"):
            raise ValueError("Only ordinary reconstructed histories can be deployed")
        self.mode,self.variant=candidate.split("-")
        self.runtime=import_module(package+".runtime_local")
        self.model=import_module(package+".model")
    def scores(self,v,previous):
        q=self.runtime.scores(v,previous)
        if not self.runtime.eligible(v):return q
        packs=self.model.predictions(v,previous,{self.mode})
        if self.mode not in packs:return q
        b=int(q.argmax());a=self.model.action(packs[self.mode],self.variant)
        if a==b:return q
        q=q.copy();q[a]=q[b]+max(1.,abs(float(q[b]))*.01)
        return q
def load():
    seal=json.loads((HERE/"freeze.json").read_bytes())
    for name,digest in seal["runtime"].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError(f"Modified frozen asset {name}")
    name="_diplom_origin_"+sha256(str(HERE).encode()).hexdigest()[:16]
    if name not in sys.modules:
        package=ModuleType(name);package.__path__=[str(HERE)]
        sys.modules[name]=package
    return Controller(seal["candidate"],name)
