"""Published ordinary-observation controller, importable without adding the experiment to sys.path."""
import importlib,sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType
HERE=Path(__file__).resolve().parent
def load(weights):
    code='_diplom_reserve_'+sha256(str(HERE).encode()).hexdigest()[:14]
    if code not in sys.modules:
        m=ModuleType(code);m.__path__=[str(HERE)];sys.modules[code]=m
    return importlib.import_module(code+'.infer_delay').load(weights)
