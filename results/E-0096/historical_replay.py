"""Выбор байтов E-0095, зафиксированных для повторов E-0096 и E-0097."""
import hashlib
import importlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(folder):
    revision = json.loads((BASE/"replay-revision.json").read_bytes())
    path = folder/"registration.json"
    if digest(path) != revision["registrations"][folder.name] or digest(Path(__file__)) != revision["loader"]:
        raise ValueError("Historical replay registration or loader changed")
    registered = json.loads(path.read_bytes())
    if folder == BASE:
        registered["sources"]["compare.py"] = revision["drivers"]["compare.py"]
    else:
        registered["source"] = revision["drivers"]["log_sarsa.py"]
    return registered


def activate():
    frozen = BASE.parent/"E-0095/historical"
    pins = reference(BASE)["sources"]
    sys.path.insert(0, str(frozen.parent))
    importlib.import_module("common")  # устанавливает пути для модулей среды
    sys.path[:0] = [str(frozen), str(frozen.parent)]
    for name in ("runtime", "series"):
        path = frozen/(name+".py")
        if digest(path) != pins[path.name]:
            raise ValueError(f"Historical source changed: {path.name}")
        if Path(importlib.import_module(name).__file__).resolve() != path:
            raise ValueError(f"Loaded the wrong historical module: {name}")
