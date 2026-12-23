"""Allowlisted bank reads, manifests and native physics."""
import json,re,sys,time
from pathlib import Path
from actor66 import HERE,ROOT,sha,torch
from maze.environment import Environment, Status
from maze.levels import Level

R=ROOT/"results"
TRAIN=R/"E-0020/train-t01/train.jsonl"
DEV=R/"E-0018/data/dev.jsonl"
SPLIT=R/"E-0047/runs/J01/split.json"
REFS={"I":R/"E-0020/itinerary/runs/I02/rl-08.jsonl","G":R/"E-0021/conditional/runs/G05-u12-dev.jsonl"}
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
      REFS["I"]:"8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9",
      REFS["G"]:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}
RUNS=HERE/"runs"


def read(path):return json.loads(path.read_bytes())
def lines(path):
    with path.open("rb") as f:return [json.loads(s) for s in f]
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def record(path,obj):
    with path.open("a",encoding="utf-8") as f:print(json.dumps(obj,ensure_ascii=False),file=f)
def secure(path):
    if path not in PINS or sha(path)!=PINS[path]:raise ValueError("unapproved input")
def bank(split):
    if split=="dev":
        secure(DEV);rows=lines(DEV);assert len(rows)==len({r["name"] for r in rows})==100
        return rows
    if split!="fit":raise ValueError(split)
    secure(TRAIN);secure(SPLIT)
    names={n for n,s in read(SPLIT).items() if s=="fit"}
    rows=[]
    with TRAIN.open("rb") as f:
        for raw in f:
            m=re.search(rb'"name"\s*:\s*"([^"]+)"',raw)
            if not m:raise ValueError("missing name")
            if m[1].decode("ascii") in names:rows.append(json.loads(raw))
    assert len(rows)==len(names)==7200 and {r["name"] for r in rows}==names
    return rows
def env_for(row):return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
def setup():torch.set_num_threads(1)
def begin(tag,files=()):
    folder=RUNS/tag;folder.mkdir(parents=True,exist_ok=False)
    sources={HERE/"actor66.py",HERE/"common66.py",R/"E-0018/policy.py",R/"E-0058/itinerary_base.py",
             *[R/"E-0047"/f for f in ("guard_base.py","direction_base.py","route_base.py")],
             *[HERE/f for f in files],*sorted((ROOT/"maze").glob("*.py"))}
    write(folder/"inputs.json",dict(tag=tag,time=time.time(),cmd=sys.argv,torch=str(torch.__version__),
         pins={str(p.relative_to(ROOT).as_posix()):h for p,h in PINS.items()},
         code={str(p.relative_to(ROOT).as_posix()):sha(p) for p in sorted(sources)}))
    return folder
