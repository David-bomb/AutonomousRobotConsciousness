"""Only T01-fit, its named witnesses, and E18-dev are available to these runners."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import json
import re
import hashlib
import time
from actor73 import HERE,ROOT,sha,torch
from maze.environment import Environment,Status
from maze.levels import Level
from maze.grid import wave
R=HERE.parent
RUNS=HERE/"runs"
TRAIN=R/"E-0020/train-t01/train.jsonl";SPLIT=R/"E-0047/runs/J01/split.json"
DEV=R/"E-0018/data/dev.jsonl";WIT=R/"E-0020/train-t01/custodian/routes.jsonl"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
 SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
 DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
 WIT:"c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"}
def read(p):return json.loads(p.read_bytes())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def record(p,x):
    with p.open("a",encoding="utf-8") as f:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)
def secure(p):
    if sha(p)!=PINS[p]:raise ValueError(f"Hash failure {p}")
def rows(path,names=None):
    secure(path)
    with path.open("rb") as f:
        for line in f:
            if names is not None:
                m=re.search(rb'"name"\s*:\s*"([^"]+)"',line)
                if not m:raise ValueError("Missing name")
                if m[1].decode("ascii") not in names:continue
            yield json.loads(line)
def bank(split):
    if split=="dev":
        rr=list(rows(DEV));assert len(rr)==len({r["name"] for r in rr})==100
        return rr
    if split!="fit":raise ValueError(split)
    secure(SPLIT);names={n for n,s in read(SPLIT).items() if s=="fit"}
    rr=list(rows(TRAIN,names));assert len(rr)==len(names)==7200
    return rr
def key(seed,r):return hashlib.sha256(f"{seed}/{r['name']}".encode()).digest()
def panel(rr):
    return [r for f in ("trees","mazes") for r in sorted((r for r in rr if r["family"]==f),key=lambda r:key(7301,r))[:24]]
def order(rr):
    reserved={r["name"] for r in panel(rr)}
    rr=sorted((r for r in rr if r["name"] not in reserved),key=lambda r:key(7302,r))
    bins=[[r for r in rr if r["family"]==f] for f in ("trees","mazes")]
    bins.append([r for r in rr if r["family"] not in ("trees","mazes")])
    return [r for i in range(66) for z,num in zip(bins,(3,3,2)) for r in z[i*num:(i+1)*num]]
def env_for(row):return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
def setup():torch.set_num_threads(1)
def begin(tag):
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    files=list(HERE.glob("*.py"))+[HERE/"growth.cpp",HERE/"growth73.dll",HERE/"protocol.md",HERE/"review-response.md"]
    write(out/"inputs.json",dict(tag=tag,time=time.time(),pins={p.name:s for p,s in PINS.items()},
           files={p.name:sha(p) for p in files},torch=str(torch.__version__)))
    return out
