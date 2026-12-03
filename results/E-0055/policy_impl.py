"""Public blind actor. The curriculum lives exclusively in the train runner."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"E-0039"


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base=module("rv55_e39_actor",OLD/"policy_impl.py")
load_policy=base.load_policy
