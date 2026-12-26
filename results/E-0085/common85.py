import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parent
sys.path[:0] = [str(HERE),str(R/"E-0078"),str(R/"E-0047"),str(R/"E-0018"),str(ROOT)]

import numpy as np
import torch
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, OFFSETS, BlindView

RUN = HERE/"runs"
BANK = R/"E-0020/train-t01/train.jsonl"
DEV = R/"E-0018/data/dev.jsonl"
J01 = R/"E-0047/runs/J01"
INDEX = J01/"index.jsonl"
E41 = R/"E-0041/runs/Y05/frozen.pt"
REF = R/"E-0041/runs/Y05/rl-10.jsonl"
SERVICE_REF = R/"E-0078/runs/AM00/original.jsonl"
PINS = {BANK:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        INDEX:"13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c",
        E41:"a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a",
        REF:"e897d69935a7a3b3286bbb6e545d7c05d86dc3a8cac22e145e9fabe6ea84a6f5",
        SERVICE_REF:"c9970a365d71b5e28d5f0ae4fa399d21bfbd7f34a57961f9f775886e2ed70099"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def admitted(path):
    if path not in PINS or sha(path) != PINS[path]:
        raise ValueError(f"unapproved input {path}")
    return path


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path, value):
    with path.open("a",encoding="utf-8") as file:
        file.write(json.dumps(value,ensure_ascii=False)+"\n")


def output(tag):
    out=RUN/tag
    out.mkdir(parents=True,exist_ok=False)
    inherited=[R/"E-0047/policy_impl.py",*[R/"E-0078"/n for n in
               ("mass_policy.py","service_expert.py","guard_base.py","direction_base.py","route_base.py")],
               R/"E-0018/policy.py",*[ROOT/"maze"/(n+".py") for n in ("environment","grid","memory","levels","interface")]]
    save(out/"pins.json",dict(files={str(p.relative_to(ROOT)):sha(p) for p in [*HERE.glob("*.py"),*inherited]},
                              data={str(p.relative_to(ROOT)):v for p,v in PINS.items()}))
    return out


def env(row):
    text="\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])
    return Environment(Level.parse(text))


def split():
    file=RUN/"AP-LOCK/split.json"
    if sha(file)!=json.loads((file.parent/"result.json").read_bytes())["sha"]:
        raise ValueError("split changed")
    return json.loads(file.read_bytes())


def lock(out):
    for path in PINS:
        admitted(path)
    idx=read(INDEX)
    bank=read(BANK)
    assert len(bank)==len(idx)==8000 and all(r["name"]==entry["name"] for r,entry in zip(bank,idx))
    roles={k:[] for k in ("fit","rl","tune","held")}
    for family in sorted({r["family"] for r in idx}):
        order=sorted([i for i,r in enumerate(idx) if r["family"]==family],
                     key=lambda i:hashlib.sha256(("85001/"+idx[i]["name"]).encode()).digest())
        fit=[i for i in order if idx[i]["role"]=="fit"]
        assert len(fit)==720
        roles["fit"].append(fit[:400])
        roles["rl"].append(fit[400:580])
        for role in ("tune","held"):
            group=[i for i in order if idx[i]["role"]==role]
            assert len(group)==40
            roles[role].append(group)
    mapped=[i for groups in roles.values() for g in groups for i in g]
    assert len(set(mapped))==len(mapped)==6600
    save(out/"split.json",roles)
    save(out/"names.json",{k:[[idx[i]["name"] for i in g] for g in v] for k,v in roles.items()})
    save(out/"result.json",dict(sha=sha(out/"split.json"),names=sha(out/"names.json"),
                                counts={k:sum(map(len,v)) for k,v in roles.items()}))

