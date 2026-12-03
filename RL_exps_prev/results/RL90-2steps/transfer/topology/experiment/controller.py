"""Public loader for the selected frozen topology controller."""
from importlib import import_module
from pathlib import Path
import json,sys,types

def load(weights=None):
    directory=Path(__file__).resolve().parent;choice=json.loads((directory/'candidate.json').read_bytes())['directory']
    if __package__:module=import_module(__package__+'.'+choice+'.topology')
    else:
        label='frozen_transfer_topology_'+choice
        if label not in sys.modules:
            pkg=types.ModuleType(label);pkg.__path__=[str(directory/choice)];sys.modules[label]=pkg
        module=import_module(label+'.topology')
    return module.load(weights)
