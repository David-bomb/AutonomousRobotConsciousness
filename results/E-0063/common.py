import hashlib
import json
from datetime import datetime,timezone
import numpy as np
import scipy
import torch
from policy_impl import HERE,ROOT,Model
from maze.levels import Level
from maze.environment import Environment

RUN = HERE/"runs"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
BASE = ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
REF = BASE.with_name("G05-u12-dev.jsonl")
PINS = {DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
        REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    if path in PINS and sha(path)!=PINS[path]:
        raise ValueError(f"unmatched input {path.name}")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def dump(path,item):
    with path.open("x",encoding="utf-8") as f:
        json.dump(item,f,ensure_ascii=False,indent=2)


def append(path,item):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(item,ensure_ascii=False)+"\n")


def start(tag,seed):
    out = RUN/tag
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"start.json",dict(tag=tag,time=datetime.now(timezone.utc).isoformat(),seed=seed,
         torch=torch.__version__,np=np.__version__,scipy=scipy.__version__,threads=1,
         source={p.name:sha(p) for p in HERE.glob("*.py")},protocol=sha(HERE/"protocol.md"),
         inputs={p.name:h for p,h in PINS.items()}))
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return out


def model():
    if sha(BASE)!=PINS[BASE]:
        raise ValueError("G05 weights changed")
    net = Model().eval()
    net.guard.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def environment(r):
    return Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))


def splits():
    rows = read(TRAIN)
    out = {"fit":[],"temp":[],"held":[]}
    for family in sorted({r["family"] for r in rows}):
        group = sorted((r for r in rows if r["family"]==family),
                       key=lambda r:hashlib.sha256(("63001/"+r["name"]).encode()).digest())
        out["fit"].extend(group[:30])
        out["temp"].extend(group[30:40])
        out["held"].extend(group[40:50])
    return out
