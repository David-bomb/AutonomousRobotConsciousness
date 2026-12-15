from datetime import datetime,timezone
import hashlib
import json
import numpy as np
import torch

from policy_impl import HERE,ROOT,Model
from maze.levels import Level

RUN = HERE/"runs"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
BASE = ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
REF = BASE.with_name("G05-u12-dev.jsonl")
LABELS = ROOT/"results/E-0041/runs/Y01L/labels.jsonl"
ROUTES = TRAIN.parent/"custodian/routes.jsonl"
GEN = ROOT/"results/E-0018/data/generate.py"
PINS = {DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
        REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44",
        LABELS:"87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69",
        ROUTES:"c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
        GEN:"8e7c4822f82d3f9b2624a6a806cf007a9fc6cbcd9a1e47f1dc84507b4edc8eb5"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checked(path):
    if path in PINS and sha(path)!=PINS[path]:
        raise ValueError(f"unmatched source: {path.name}")


def read(path):
    checked(path)
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def subset(path,names):
    checked(path)
    out = {}
    with path.open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            if r["name"] in names:
                assert r["name"] not in out
                out[r["name"]] = r
    assert out.keys()==names
    return out


def dump(path,item):
    with path.open("x",encoding="utf-8") as f:
        json.dump(item,f,ensure_ascii=False,indent=2)


def append(path,item):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(item,ensure_ascii=False)+"\n")


def start(tag):
    out = RUN/tag
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"start.json",dict(tag=tag,time=datetime.now(timezone.utc).isoformat(),torch=torch.__version__,
         numpy=np.__version__,threads=1,protocol=sha(HERE/"protocol.md"),source={p.name:sha(p) for p in HERE.glob("*.py")},
         pins={str(p.relative_to(ROOT)):h for p,h in PINS.items()}))
    torch.manual_seed(69001)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return out


def model():
    checked(BASE)
    net = Model().eval()
    net.guard.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def level(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
