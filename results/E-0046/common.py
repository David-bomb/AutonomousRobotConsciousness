import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network
import torch


RUNS=HERE/"runs"
Z=ROOT/"results/E-0032/runs/Z01d"
BASE=ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
TRAIN=ROOT/"results/E-0020/train-extra/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
PINS={TRAIN:"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,value):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(value,ensure_ascii=False)+"\n")


def records(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def bank(path):
    if path not in (TRAIN,DEV) or sha(path)!=PINS[path]:
        raise ValueError("unapproved bank")
    return records(path)


def initial():
    if sha(BASE)!=PINS[BASE]:raise ValueError("unapproved G05")
    net=Network().eval()
    net.guard.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
