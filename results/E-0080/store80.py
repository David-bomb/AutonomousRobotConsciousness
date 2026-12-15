import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sensor_policy import ROOT,G05,GUARDED,BlindView,MOVES,MaskNet,Gate
from maze.environment import Environment, Status
from maze.levels import Level

HERE = Path(__file__).resolve().parent
TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
ROUTES = TRAIN.parent/"custodian/routes.jsonl"
BASELINE = G05.with_name("G05-u12-dev.jsonl")
PINS = {TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        ROUTES:"c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
        G05:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
        BASELINE:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}
torch.set_num_threads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(path):
    if path in PINS and sha(path)!=PINS[path]:
        raise ValueError(f"unapproved content: {path}")
    return [json.loads(s) for s in path.read_bytes().splitlines()]

def write(path,data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def append(path,data):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

def split():
    bank=rows(TRAIN)
    perm=np.random.default_rng(8011).permutation(len(bank))
    return {k:[bank[i] for i in idx] for k,idx in
            (("fit",perm[:1200]),("held",perm[1200:1440]),("rl",perm[1440:]))}

def env_for(case):
    return Environment(Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]])))

def start(stage,extra=None):
    files=[*HERE.glob("*.py"),G05,ROOT/"results/E-0018/policy.py"]
    files += [GUARDED/(m+".py") for m in ("route_base","direction_base","policy_impl")]
    files += [ROOT/"maze"/(m+".py") for m in ("grid","levels","environment","interface","memory")]
    write(HERE/(stage+"-start.json"),dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
          python=sys.version,torch=str(torch.__version__),numpy=np.__version__,config=extra,
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    return time.perf_counter()

def end(stage,clock,data):
    write(HERE/(stage+"-end.json"), dict(seconds=time.perf_counter()-clock,**data))

def gpu():
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,768*1024**2/total),0)
    return torch.device("cuda:0")

def save_net(net,name):
    with (HERE/name).open("xb") as f:
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},f)

def load_net(kind,name,device="cpu"):
    net=(MaskNet() if kind=="mask" else Gate()).to(device)
    net.load_state_dict(torch.load(HERE/name,map_location=device,weights_only=True))
    return net.eval()

