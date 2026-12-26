import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT),str(HERE)]

import numpy as np
import torch
from switch import BlindView,Model,MOVES,PROGRAMS,drivers,expert_index,flags,static_features
from maze.environment import Environment,Status
from maze.levels import Level

RESULTS=ROOT/"results"
RUN=HERE/"runs"
BANK=RESULTS/"E-0020/train-t02/train.jsonl"
DEV=RESULTS/"E-0018/data/dev.jsonl"
WEIGHTS=(RESULTS/"E-0020/itinerary/runs/I02/frozen.pt",RESULTS/"E-0021/conditional/runs/dagger-frozen.pt",
         RESULTS/"E-0041/runs/Y05/frozen.pt",RESULTS/"E-0057/runs/GR02t/step-08.pt")
REFERENCES=(RESULTS/"E-0020/itinerary/runs/I02/rl-08.jsonl",RESULTS/"E-0021/conditional/runs/G05-u12-dev.jsonl",
            RESULTS/"E-0041/runs/Y05/rl-10.jsonl",RESULTS/"E-0057/runs/GR03/rl-08.jsonl")
PINS={DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
PINS.update(zip(WEIGHTS,("2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695",
                         "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
                         "a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a",
                         "315ffb68b8240077a3414c6b3277c57e6ff0863c85150dc02b0841c923fd1c6c")))
PINS.update(zip(REFERENCES,("8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9",
                            "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44",
                            "e897d69935a7a3b3286bbb6e545d7c05d86dc3a8cac22e145e9fabe6ea84a6f5",
                            "3d35ddcbbefc212b675df3af28061fe421737d92a9f8ba189355b456ab8574f7")))


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def write(path,r):path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


def admitted(path):
    if path==BANK:
        pins=json.loads((HERE/"data-release.json").read_text(encoding="utf-8"))
        for name,expected in pins["release_files"].items():
            if name not in ("manifest.json","admitted-train.json","release-check.json") or sha(BANK.parent/name)!=expected:
                raise ValueError("T02 release changed")
        expected=pins["train_sha256"]
    else:
        if path not in PINS:raise ValueError("unapproved input")
        expected=PINS[path]
    if sha(path)!=expected:raise ValueError(("input changed",path))
    return path


def initial():
    torch.manual_seed(64002);m=Model()
    for sub,path in zip(m.experts,WEIGHTS):
        sub.load_state_dict(torch.load(admitted(path),map_location="cpu",weights_only=True))
    return m.eval()


def output(tag):
    p=RUN/tag;p.mkdir(parents=True,exist_ok=False)
    write(p/"inputs.json",dict(code={f.name:sha(f) for f in HERE.glob("*.py")},
                               pins={str(k.relative_to(ROOT)):v for k,v in PINS.items()},
                               release=sha(HERE/"data-release.json") if (HERE/"data-release.json").exists() else None))
    return p


def environment(r):return Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))


def record(e,actions,row):
    return dict(name=row["name"],family=row["family"],moves=actions,steps=e.steps,status=e.status.name,
                success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,
                reward=float(e.status is Status.SUCCESS)-.0005*min(e.steps,200))


def run_program(m,row,program,physical_probe=False):
    e=environment(row);d=drivers(m);actions=[];switch_at=None;old=(False,)*3;probe=None
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);bits=flags(v)
        if any(a and not b for a,b in zip(old,bits)):raise ValueError("observation trigger regressed")
        old=bits;actual=expert_index(program,bits)
        if actual!=PROGRAMS[program][0] and switch_at is None:switch_at=e.steps
        a=MOVES.index(d[actual](v))
        if physical_probe and probe is None:
            ids=np.array([expert_index(j,bits) for j in range(len(PROGRAMS))])
            choices={j:(a if j==actual else MOVES.index(d[j](v))) for j in np.unique(ids)}
            commands=np.array([choices[j] for j in ids])
            if len(set(commands))>1:probe=commands
        actions.append(str(a));e.step(MOVES[a])
    return dict(**record(e,"".join(actions),row),program=program,switch_at=switch_at),probe


def split():
    path=RUN/"K-LOCK/split.json"
    if sha(path)!=json.loads((RUN/"K-LOCK/result.json").read_text(encoding="utf-8"))["sha"]:
        raise ValueError("training panel changed")
    return json.loads(path.read_text(encoding="utf-8"))
