"""M-45. Publish an evaluation intent once. Do not retry unknown measurements.
Switch only the first file creation in the two registered evaluators. All subsequent files use the prior protocol.
"""
from scope112 import *
import cutlist112
import contextlib
from unittest.mock import patch
ENTRY=Path(__file__)
MARKERS={'once112':'dev-start.json','sealedfreeze112':'evaluation-start.json'}
def reserve(target,payload):
    require(target.name in MARKERS.values() and target.is_relative_to(X) and '..'not in target.parts and permitted(target),'intent path')
    data=pack(payload);target.parent.mkdir(parents=True,exist_ok=True)
    require(target.parent.resolve()==target.parent,'alias')
    with target.open('xb') as f:
        require(f.write(data)==len(data),'short intent')
        f.flush();os.fsync(f.fileno())
    require(digest(target)==sha(data),'intent changed')
    return sha(data)
@contextlib.contextmanager
def install(module,claims):
    base=module.save
    marker=MARKERS[module.__name__]
    require(base is save,'foreign installation')
    def guarded(p,x):
        if p.name!=marker:return base(p,x)
        key=reserve(p,x)
        require(name(p)not in claims,'duplicate write')
        claims[name(p)]=key
        return key
    with patch.object(module,'save',guarded):yield
    require(module.save is base,'installation not scoped')
