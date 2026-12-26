"""Фиксированные банки E61 и неизменяемые входные манифесты."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from actor61 import HERE, ROOT, torch
from maze.environment import Environment, Status
from maze.levels import Level

R=ROOT/"results"
TRAIN=R/"E-0020/train-t01/train.jsonl"
DEV=R/"E-0018/data/dev.jsonl"
SPLIT=R/"E-0047/runs/J01/split.json"
TRACKS={"witness":R/"E-0047/runs/J01/index.jsonl",
        "A":R/"E-0053/runs/P03A/episodes.jsonl","B":R/"E-0053/runs/P03B/episodes.jsonl"}
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
      TRACKS["witness"]:"13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c",
      TRACKS["A"]:"2cccbc3d6fc41b4a875fa00619b4172619c5758528419c073be7d4d153119743",
      TRACKS["B"]:"c4713d7c603948ada3282299058dace66ed75fbb1d47d67e92214ddc13f155bd"}
RUNS=HERE/"runs"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:return [json.loads(s) for s in f]


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")


def record(path,obj):
    with path.open("a",encoding="utf-8") as f:print(json.dumps(obj,ensure_ascii=False),file=f)


def secure(path):
    if path not in PINS or PINS[path]!=sha(path):raise ValueError(f"Unregistered or changed bank {path}")


def select(path,names):
    secure(path)
    with path.open("rb") as f:
        for i,raw in enumerate(f):
            m=re.search(rb'"name"\s*:\s*"([^"]+)"',raw)
            if not m:raise ValueError("T01 name missing")
            if m[1].decode("ascii") in names:yield i,json.loads(raw)


def panel_names():
    secure(SPLIT)
    split=read(SPLIT)
    out={}
    for role,keep in (("fit",150),("held",20)):
        groups={}
        for name,val in split.items():
            if val==role:groups.setdefault(name.split("-")[-2],[]).append(name)
        assert len(groups)==10
        ordered={family:sorted(items,key=lambda n:hashlib.sha256(("61001/"+n).encode()).digest())
                  for family,items in groups.items()}
        out[role]=[n for f in sorted(ordered) for n in ordered[f][:keep]]
    return out


def allowed_bank(role):
    if role=="dev":
        secure(DEV);rows=lines(DEV)
        assert len({r["name"] for r in rows})==len(rows)==100
        return rows
    secure(SPLIT)
    if role=="rl":names={n for n,v in read(SPLIT).items() if v=="fit"}
    elif role=="panel":names=set(sum(panel_names().values(),[]))
    else:raise ValueError("Unexpected split")
    rows=[r for i,r in select(TRAIN,names)]
    assert {r["name"] for r in rows}==names and len(rows)==len(names)
    return rows


def env_for(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def setup():
    torch.set_num_threads(1)


def begin(phase,sources):
    folder=RUNS/phase
    folder.mkdir(parents=True,exist_ok=False)
    for p in (HERE/"actor61.py",ROOT/"results/E-0018/policy.py",*sorted((ROOT/"maze").glob("*.py"))):
        sources.add(p)
    write(folder/"inputs.json",dict(phase=phase,started=time.time(),pins={p.relative_to(ROOT).as_posix():v for p,v in PINS.items()},
           sources={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(sources)},torch=str(torch.__version__),cmd=sys.argv))
    return folder


def save_weights(net,path):torch.save({k:t.detach().cpu() for k,t in net.state_dict().items()},path)
