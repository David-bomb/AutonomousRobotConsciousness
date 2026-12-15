"""Normal late policy entry. A new episode is identified by the public missing last move."""
from hashlib import sha256
from importlib import import_module
import json,sys
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent

class Controller:
    def __init__(self,package,config):
        self.parent=import_module(package+'.public_runtime').wave()
        self.routes=import_module(package+'.route_policy');self.config=config;self.previous=None,None

    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None)
        self.previous=v.fuel_distance,v.repair_distance
        q=self.parent.scores(v,h);b=int(q.argmax());a=self.routes.action(v,h,b,self.config)
        if a==b:return q
        q=q.copy();q[a]=q[b]+max(1.,abs(float(q[b]))*.01);return q

def load(weights):
    decoded=json.loads(weights);raw=(HERE/'freeze.json').read_bytes();seal=json.loads(raw)
    if decoded.get('freeze')!=sha256(raw).hexdigest() or decoded.get('policy')!=seal['policy']:
        raise ValueError('Unregistered terminal policy weights')
    for name,h in seal['runtime'].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=h:raise ValueError('Changed terminal policy asset '+name)
    package='_diplom_terminal_'+sha256(str(HERE).encode()).hexdigest()[:16]
    if package not in sys.modules:
        module=ModuleType(package);module.__path__=[str(HERE)];sys.modules[package]=module
    return Controller(package,seal['config'])
