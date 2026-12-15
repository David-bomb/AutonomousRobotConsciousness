"""Entry point for independent use or composition with the frozen wave4 scorer."""
from importlib import import_module
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

def load(path=None):
    folder=Path(__file__).resolve().parent
    name="_diplom_wave4_single_service_"+sha256(str(folder).encode()).hexdigest()[:12]
    if name not in sys.modules:
        package=ModuleType(name)
        package.__path__=[str(folder)]
        sys.modules[name]=package
    return import_module(name+".trained").load(path)
