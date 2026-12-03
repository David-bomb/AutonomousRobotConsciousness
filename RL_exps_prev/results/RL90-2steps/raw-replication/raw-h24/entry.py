"""Public controller ABI for a freshly loaded map episode."""
import importlib.util,sys
from pathlib import Path
name='_diplom_joint_history_future_model'
if name not in sys.modules:
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('joint_model.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
def load(blob):return sys.modules[name].load(blob)
