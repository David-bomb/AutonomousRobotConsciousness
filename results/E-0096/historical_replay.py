"""Выбор байтов E-0095, зафиксированных для повторов E-0096 и E-0097."""
import hashlib
import importlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_revision():
    fix = json.loads((BASE/"seed-revision.json").read_bytes())
    change = json.loads((BASE/"block-revision.json").read_bytes())
    if (digest(BASE/"replay-revision.json") != fix["previous"]
            or digest(BASE/"seed-revision.json") != change["previous"]
            or digest(BASE/"legacy-blocks.json") != change["legacy"]
            or digest(BASE/"legacy-evaluations.json") != change["evaluations"]
            or digest(BASE.parent/"E-0095/block_restore.py") != change["guard"]
            or digest(Path(__file__)) != change["loader"]):
        raise ValueError("SARSA block revision does not match the replay loader")
    fix.update(compare=change["compare"],loader=change["loader"])
    return fix


def reference(folder):
    fix = seed_revision()
    revision = json.loads((BASE/"replay-revision.json").read_bytes())
    path = folder/"registration.json"
    if digest(path) != revision["registrations"][folder.name]:
        raise ValueError("Historical replay registration changed")
    registered = json.loads(path.read_bytes())
    if folder == BASE:
        registered["sources"]["compare.py"] = fix["compare"]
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
