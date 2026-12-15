"""Registered data sources and shared experiment bookkeeping."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
HERE=Path(__file__).resolve().parent
DIP=HERE.parents[1]
sys.path[:0]=[str(HERE),str(DIP/"results/E-0018"),str(DIP)]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, MOVES
import torch
from policy_impl import Network

TRAIN=DIP/"results/E-0020/train-t01/train.jsonl"
DEV=DIP/"results/E-0018/data/dev.jsonl"
BASE=DIP/"results/E-0021/conditional/runs/dagger-frozen.pt"
SPLIT=DIP/"results/E-0041/runs/Y01L/split.json"
TRACES=DIP/"results/E-0041/runs/Y01D/traces.jsonl"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
      SPLIT:"518aae3d22f4bafa7e522e9660781959dba76e42a273aff57693ef1de7f93799",
      TRACES:"b31fd3cafbd7b108daa39ebd8de9e0d4c08f45b47f963a64af5a04179a4bdebf"}
RUNS=HERE/"runs"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(path):
    if sha(path)!=PINS[path]:
        raise ValueError(f"pin mismatch: {path}")

def bank(path):
    if path not in (TRAIN,DEV,TRACES):
        raise ValueError(path)
    verify(path)
    return [json.loads(v) for v in path.read_bytes().splitlines()]

def write(p,v):
    with p.open("x",encoding="utf-8") as f:
        json.dump(v,f,allow_nan=False,ensure_ascii=False,indent=2)

def append(p,v):
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps(v,allow_nan=False)+"\n")

def start(name,parameters):
    out=RUNS/name
    out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(out/"sources.zip","x",compression=zipfile.ZIP_DEFLATED) as source:
        for p in sorted(HERE.glob("*.py")):
            source.write(p,p.name)
    write(out/"inputs.json",dict(utc=time.time(),parameters=parameters,pins={p.name+"@"+p.parent.name:h for p,h in PINS.items()},
              torch=str(torch.__version__),code={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
              physics={p:sha(DIP/"maze"/(p+".py")) for p in ("grid","levels","environment","interface","memory")},
              blind=sha(DIP/"results/E-0018/policy.py")))
    return out

def environment(row):
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    return Environment(level)

def initialise(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net=Network()
    verify(BASE)
    net.guard.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return net.eval()

def pack(path,net,mode):
    if path.exists():
        raise FileExistsError(path)
    torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},mode=mode),path)

def gpu():
    device=torch.device("cuda:0")
    cap=int(.45*1024**3)
    prop=torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.,cap/prop.total_memory),device)
    return device

def gpu_report():
    used=torch.cuda.max_memory_reserved()
    assert used<=int(.45*1024**3)
    return dict(name=torch.cuda.get_device_name(),reserved=used,allocated=torch.cuda.max_memory_allocated())
