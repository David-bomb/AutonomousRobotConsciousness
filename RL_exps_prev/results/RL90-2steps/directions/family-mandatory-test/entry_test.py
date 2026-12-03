"""One observation per step and exactly the two previous actual sensor values."""
import importlib.util,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent
class Controller:
    def __init__(self,policy,name,key):self.policy=policy;self.name=name;self.key=key;self.previous=(None,None)
    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance);return self.policy.adjusted(self.name,self.key,v,h)
def load(weights):
    cfg=json.loads(weights);raw=(HERE/'freeze.json').read_bytes();f=json.loads(raw)
    if cfg['freeze']!=sha256(raw).hexdigest() or cfg['arm'] not in ('family','ordinary','proof'):raise ValueError('Unregistered selection')
    for n,h in f['runtime'].items():
        if sha256((HERE/n).read_bytes()).hexdigest()!=h:raise ValueError('Changed mandatory asset '+n)
    key='_diplom_mandatory_'+sha256(str(HERE).encode()).hexdigest()[:14]
    if key not in sys.modules:
        sp=importlib.util.spec_from_file_location(key,HERE/'mandatory_policy.py');module=importlib.util.module_from_spec(sp);sys.modules[key]=module;sp.loader.exec_module(module)
    return Controller(sys.modules[key],cfg['arm'],f['preset'])
