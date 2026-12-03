import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]

import numpy as np
import torch
from maze.environment import Environment, Status
from maze.levels import Level
from policy_impl import BlindView, MOVES, OFFSETS, Model, Policy, graph

RUN=HERE/"runs"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
ROUTES=BANK.parent/"custodian/routes.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
BASE=ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
REF=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
PINS={BANK:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      ROUTES:"c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
      REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,r):path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
def read(path):return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]
def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


@lru_cache(maxsize=6)
def admitted(path):
    if path not in PINS or sha(path)!=PINS[path]:raise ValueError(("input not admitted",path))
    return path


def output(tag):
    out=RUN/tag;out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(code={f.name:sha(f) for f in HERE.glob("*.py")},
                                 pins={str(p.relative_to(ROOT)):v for p,v in PINS.items()}))
    return out


def initial():
    torch.manual_seed(67003)
    m=Model().eval()
    m.guard.load_state_dict(torch.load(admitted(BASE),weights_only=True,map_location="cpu"))
    return m


def environment(r):return Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))


def lock(out):
    bank=read(admitted(BANK))
    for p in PINS:admitted(p)
    panels={p:[] for p in ("fit","tune","held","rl")}
    for family in sorted({r["family"] for r in bank}):
        ids=[i for i,r in enumerate(bank) if r["family"]==family]
        assert len(ids)==800
        ids.sort(key=lambda i:hashlib.sha256(("67001/"+bank[i]["name"]).encode()).digest())
        for key,group in zip(panels,(ids[:80],ids[80:90],ids[90:110],ids[110:])):
            panels[key].append(group)
    assert len(set(i for rows in panels.values() for fam in rows for i in fam))==len(bank)==8000
    write(out/"split.json",panels);write(out/"result.json",dict(sha=sha(out/"split.json")))


def split():
    path=RUN/"W-LOCK/split.json"
    if sha(path)!=json.loads((path.parent/"result.json").read_text())["sha"]:raise ValueError("split changed")
    return json.loads(path.read_text())
