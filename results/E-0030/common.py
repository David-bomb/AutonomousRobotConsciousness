"""Shared native bank loader and deterministic evaluation for the U series."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network
import numpy as np
import torch

RUNS=HERE/"runs"
BANKS={"train":(ROOT/"results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
BASE=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
J01=ROOT/"results/E-0020/vision/runs/J01t"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")


def append(p,v):
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps(v,ensure_ascii=False)+"\n")


def output(tag):
    out=RUNS/tag
    out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(tag=tag,time=time.time(),banks={k:v[1] for k,v in BANKS.items()},
        sha256={p.name:sha(p) for p in [*sorted(HERE.glob("*.py")),BASE]}))
    torch.set_num_threads(1)
    return out


def bank(key):
    path,digest=BANKS[key]
    if sha(path)!=digest: raise ValueError("unapproved bank")
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def initial():
    torch.manual_seed(30003)
    net=Network()
    if sha(BASE)!="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
        raise ValueError("base mismatch")
    net.base.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def trip(row,net,rng=None,constant=False):
    env=environment(row)
    enc=Encoder(net)
    device=next(net.parameters()).device
    seq,items=[],[]
    while env.status is Status.RUNNING:
        args=enc.encode(BlindView.observe(env.view))
        with torch.no_grad():
            logits=net(*(torch.as_tensor(a,device=device) for a in args),constant=constant)
            if rng is None:
                a=int(logits.argmax())
            else:
                p=(logits/.65).softmax(-1).cpu().numpy().astype(float)
                a=int(rng.choice(8,p=p/p.sum()))
                if (p>1e-8).sum()>1: items.append((*args,a))
        seq.append(str(a))
        env.step(MOVES[a])
    return dict(name=row["name"],family=row["family"],status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq)),items


def evaluate(net,out,tag,constant=False):
    rows=[]
    for row in bank("dev"):
        r,_=trip(row,net,constant=constant)
        append(out/f"{tag}.jsonl",r)
        rows.append(r)
    success=sum(r["success"] for r in rows)
    steps=sum(r["steps"] for r in rows if r["success"])
    append(out/"scores.jsonl",dict(tag=tag,success=success,successful_steps=steps,
        families=dict(Counter(r["family"] for r in rows if r["success"])),
        reasons=dict(Counter(r["status"] for r in rows))))
    return success,-steps

