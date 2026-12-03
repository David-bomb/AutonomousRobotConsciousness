import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
sys.path[:0] = [str(HERE), str(R / "E-0018"), str(ROOT)]
import numpy as np
import torch
from maze.environment import Environment, Status
from maze.levels import Level
from mass_policy import BlindView, MOVES, Model, Encoder, tensors

RUN = HERE / "runs"
BANK = R / "E-0020/train-t01/train.jsonl"
DEV = R / "E-0018/data/dev.jsonl"
LABELS = R / "E-0041/runs/Y01L/labels.jsonl"
ROLES = R / "E-0041/runs/Y-SPLIT0/split.json"
WEIGHT = R / "E-0041/runs/Y05/frozen.pt"
REF = R / "E-0041/runs/Y05/rl-10.jsonl"
PINS = {BANK: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        LABELS: "87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69",
        ROLES: "bc3c8fb42dc37346a44915395a7a49d057f4e78b5144edda08ffc1a3f56a2d5d",
        WEIGHT: "a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a",
        REF: "e897d69935a7a3b3286bbb6e545d7c05d86dc3a8cac22e145e9fabe6ea84a6f5"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def admitted(path):
    if path not in PINS or sha(path) != PINS[path]:
        raise ValueError(f"unapproved input: {path}")
    return path


def read(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False) + "\n")


def output(tag):
    path = RUN / tag
    path.mkdir(parents=True, exist_ok=False)
    write(path / "inputs.json", {"code": {f.name: sha(f) for f in HERE.glob("*.py")},
                                 "pins": {str(k.relative_to(ROOT)): v for k, v in PINS.items()}})
    return path


def initial():
    torch.manual_seed(78002)
    model = Model()
    model.source.load_state_dict(torch.load(admitted(WEIGHT), map_location="cpu", weights_only=True))
    return model.eval()


def env(row):
    text = "\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])
    return Environment(Level.parse(text))


def lock(out):
    for path in PINS:
        admitted(path)
    bank = read(BANK)
    roles = json.loads(ROLES.read_text(encoding="utf-8"))
    panels = {}
    for role, size in (("tune", 10), ("held", 20), ("fit", 80)):
        names = set(roles[role])
        blocks = []
        for family in sorted({row["family"] for row in bank}):
            eligible = [i for i, row in enumerate(bank) if row["name"] in names and row["family"] == family]
            ranked = sorted(eligible, key=lambda i: hashlib.sha256(("78001/" + bank[i]["name"]).encode()).digest())
            if len(ranked) < size:
                raise ValueError((role, family))
            blocks.append(ranked[:size])
        panels[role] = blocks
    all_ids = [i for blocks in panels.values() for block in blocks for i in block]
    assert len(set(all_ids)) == len(all_ids) == 1100
    write(out / "split.json", panels)
    write(out / "result.json", {"sha": sha(out / "split.json"), "sizes": [100, 200, 800]})


def split():
    p = RUN / "AM-LOCK/split.json"
    if sha(p) != json.loads((p.parent / "result.json").read_text())["sha"]:
        raise ValueError("split changed")
    return json.loads(p.read_text())
