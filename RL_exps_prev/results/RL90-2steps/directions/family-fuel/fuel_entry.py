"""Standard bytes-to-controller entry for both registered heads."""
import json,sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from types import ModuleType
HERE=Path(__file__).resolve().parent
class Controller:
    def __init__(self,package,name,key):
        mod=import_module(package+'.fuel_policy_local');self.parent=mod.wave();self.policy=mod.make(name,key);self.previous=(None,None)
    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        q=self.parent.scores(v,h);b=int(q.argmax());a=self.policy.decide(v,h,b)
        if a==b:return q
        q=q.copy();q[a]=q[b]+max(1.,abs(float(q[b]))*.01);return q
def load(weights):
    r=json.loads(weights);raw=(HERE/'freeze.json').read_bytes();f=json.loads(raw)
    if r['freeze']!=sha256(raw).hexdigest() or r['arm'] not in ('family','ordinary'):raise ValueError('Unregistered selection')
    for n,h in f['runtime'].items():
        if sha256((HERE/n).read_bytes()).hexdigest()!=h:raise ValueError('Changed asset '+n)
    package='_diplom_fuel_'+sha256(str(HERE).encode()).hexdigest()[:14]
    if package not in sys.modules:
        m=ModuleType(package);m.__path__=[str(HERE)];sys.modules[package]=m
    return Controller(package,r['arm'],f['preset'])
