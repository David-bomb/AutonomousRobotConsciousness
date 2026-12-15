import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from policy_impl import Actor, Encoder, G, HERE, MOVES, Network, R, ROOT, BlindView, initial, load_net, sha, single, tensors
from maze.environment import Environment, Status
from maze.levels import Level
sys.path.remove(str(HERE))
sys.path.insert(0,str(HERE))

RUNS=HERE/"runs"
BANKS={
    "train":(R/"E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
    "dev":(R/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
}
GAMMA=.997
LAMBDA=.95
TEMP=.85
LIMIT=int(1.4*1024**3)


def save(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def log(path,data):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")


def bank(split):
    p,h=BANKS[split]
    if sha(p)!=h:
        raise ValueError(f"{split} hash differs")
    data={r["name"]:r for r in lines(p)}
    if len(data)!=(8000 if split=="train" else 100):
        raise ValueError("Unexpected bank size")
    return data


def env_for(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def schedule(rows):
    """Four complete, independently shuffled passes, without a repeat within a pass."""
    rng=np.random.default_rng(3902)
    groups=[[n for n in sorted(rows) if rows[n]["family"]==f] for f in sorted({r["family"] for r in rows.values()})]
    if len(groups)!=10 or any(len(g)!=800 for g in groups):
        raise ValueError("Expected balanced T01")
    result=[]
    for _ in range(4):
        per=[rng.permutation(g) for g in groups]
        for i in range(800):
            result.extend(str(per[k][i]) for k in rng.permutation(10))
    return result


def reference():
    p=G.parent/"runs/G05-u12-dev.jsonl"
    if sha(p)!="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44":
        raise ValueError("Historical G05 trace changed")
    return {r["name"]:r for r in lines(p)}
