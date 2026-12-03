"""Positive list of inputs, per-stage physical call ledger and scientific run registration."""
import hashlib
import json
import os
from pathlib import Path
import time

from policy_impl import BASE,HERE,ROOT,SOURCES
from maze.environment import Environment, Status
from maze.levels import Level

RUN=HERE/"runs"
TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
ROLES=SOURCES/"runs/CP-LOCK/split.json"
TAPES=(SOURCES/"runs/CP-P/episodes.jsonl",SOURCES/"runs/CP-T/episodes.jsonl")
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      ROLES:"a05d17bd8a7adbe071b23633a9b4b72552a71873a95d7f09b3f102038362bea9",
      TAPES[0]:"466a7b4c59e0554c33108e4804cf49c964734b38e535a2db4f9deaba4635ae4b",
      TAPES[1]:"bb988a780c4ec976ce3802e07e8512c92bd528096fd0dacc6866e925d80c2aff",
      BASE:"a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"}
CARD=ROOT/"docs/experiments/E-0091-offline-continuations.md"
JOURNAL=ROOT/"docs/experiments/journal.md"

def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def hashed(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def save(path,data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,indent=2,allow_nan=False)

def get(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]

def log(path,data):
    with path.open("a",encoding="utf-8") as file:
        file.write(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

def open_input(out,path):
    digest=sha(path)
    if path in PINS and PINS[path]!=digest:raise ValueError(f"Hash changed: {path}")
    log(out/f"files-{os.getpid()}.jsonl",dict(path=str(path),sha256=digest))
    return path

def bank(out,split):
    path={"train":TRAIN,"dev":DEV}[split]
    return {r["name"]:r for r in lines(open_input(out,path))}

def env(out,g,kind,**context):
    log(out/f"calls-{os.getpid()}.jsonl",dict(name=g["name"],kind=kind,**context))
    return Environment(Level.parse("\n".join([g["name"],f'{g["fuel"]} {g["health"]}',*g["grid"]])))

def begin(stage):
    out=RUN/stage
    out.mkdir(parents=True,exist_ok=False)
    stamp=time.strftime("%Y-%m-%d %H:%M:%S %z")
    record=f"\nE-0091, {stage}, {stamp}. Регистрация конкретного запуска до обработки данных. [Протокол](../../results/E-0091/protocol.md), [манифест](../../results/E-0091/runs/{stage}/start.json).\n"
    for path in (CARD,JOURNAL):
        with path.open("a",encoding="utf-8") as file:file.write(record)
    src=[HERE/f for f in ("policy_impl.py","experiment.py","protocol.md","hypothesis.md")]
    src += [p for p in (HERE/f for f in ("buffer.py","fit.py","physical.py")) if p.exists()]
    src += [SOURCES/f for f in ("service_expert.py","guard_base.py","direction_base.py","route_base.py")]
    src += [ROOT/"results/E-0018/policy.py"]+[ROOT/"maze"/(f+".py") for f in ("environment","grid","levels","interface","memory")]
    save(out/"start.json",dict(stage=stage,time=stamp,sources={str(p.relative_to(ROOT)):sha(p) for p in src}))
    open_input(out,BASE)
    return out

def fields(v):
    serial=[v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,
            v.last_move.name if v.last_move is not None else None,v.moved]
    return hashed(json.dumps(serial,separators=(",",":")))

def device():
    import torch
    torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError("CUDA is required")
    torch.cuda.set_per_process_memory_fraction(.85*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    return torch.device("cuda")
