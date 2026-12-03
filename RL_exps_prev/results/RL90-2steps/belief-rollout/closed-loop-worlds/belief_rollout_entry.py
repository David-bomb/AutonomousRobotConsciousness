"""Standalone loader for an ordinary closed-loop belief-rollout controller."""
import importlib.util,sys
from pathlib import Path
_ROOT=Path(__file__).resolve().parent
def _module(name,file):
    spec=importlib.util.spec_from_file_location(name,_ROOT/file)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod
_core=_module('_closedloop_worlds_core','core.py')
_original=sys.modules.get('core')
try:
    sys.modules['core']=_core
    _impl=_module('_closedloop_worlds_ordinary','ordinary.py')
finally:
    if _original is None:sys.modules.pop('core',None)
    else:sys.modules['core']=_original
def load(blob):return _impl.load(blob)
