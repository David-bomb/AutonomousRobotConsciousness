import hashlib
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from policy_impl import BlindView, MOVES, Network, ROOT
from maze.environment import Environment, Status
from maze.levels import Level
import torch

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
BASE=ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
ROUTES=ROOT/"results/E-0041/runs/Y01L/labels.jsonl"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
      ROUTES:"87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,value):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(value,ensure_ascii=False)+"\n")


def records(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def bank(path):
    if path not in (TRAIN,DEV) or sha(path)!=PINS[path]:raise ValueError("unapproved bank")
    return records(path)


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def initial():
    if sha(BASE)!=PINS[BASE]:raise ValueError("unapproved initial weights")
    net=Network().eval()
    net.guard.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net
