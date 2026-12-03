import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]

from maze.environment import Environment, Status
from maze.levels import Level
from policy_impl import BlindView, MOVES, Model, Policy, np, torch

RUN=HERE/"runs"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
REF=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
WEIGHTS=(ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt",ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt",
         ROOT/"results/E-0041/runs/Y05/frozen.pt",ROOT/"results/E-0061/runs/H05/selected.pt")
PINS={BANK:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}
PINS.update(zip(WEIGHTS,("a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
                         "2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695",
                         "a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a",
                         "f703e95b34289f6c23149cf3dcefc293e75e924bc3414628b204aebaf633525c")))


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def admitted(path):
    if path not in PINS or sha(path)!=PINS[path]:raise ValueError(("unapproved input",path))
    return path


def read(path):return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]
def write(path,r):path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


def output(tag):
    out=RUN/tag;out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(code={f.name:sha(f) for f in HERE.glob("*.py")},
                                 pins={str(p.relative_to(ROOT)):v for p,v in PINS.items()}))
    return out


def initial():
    torch.manual_seed(72002);m=Model()
    for sub,path in zip((m.guard,m.itinerary,m.service,m.future),WEIGHTS):
        sub.load_state_dict(torch.load(admitted(path),map_location="cpu",weights_only=True))
    return m.eval()


def environment(r):return Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))


def clone(e):
    child=copy(e);child._memory=copy(e._memory)
    assert child._memory is not e._memory
    return child


def signature(e):
    return (e.level,e.position,e.fuel,e.health,e.steps,e.refuels,e.repairs,e.status,
            e.view,e._memory.grid,e.last_move,e.moved,e.health_period,e.limit)


def record(e,moves):
    return dict(moves="".join(map(str,moves)),steps=e.steps,success=int(e.status is Status.SUCCESS),
                status=e.status.name,refuels=e.refuels,repairs=e.repairs,
                reward=float(e.status is Status.SUCCESS)-.0005*min(e.steps,200))


def draw(ids,p,rng):
    u=rng.random()
    return int(ids[min(len(ids)-1,np.searchsorted(np.cumsum(p),u,side="right"))])


def split():
    path=RUN/"A-LOCK/order.json"
    if sha(path)!=json.loads((path.parent/"result.json").read_text())["sha"]:raise ValueError("order changed")
    return json.loads(path.read_text())


def lock(out):
    bank=read(admitted(BANK))
    for path in PINS:admitted(path)
    rng=np.random.default_rng(72001);families=sorted({r["family"] for r in bank})
    groups=[rng.permutation([i for i,r in enumerate(bank) if r["family"]==f]) for f in families]
    assert len(groups)==10 and all(len(g)==800 for g in groups)
    ids=[int(groups[j][k]) for k in range(800) for j in rng.permutation(10)]
    assert len(set(ids))==len(bank)==8000
    write(out/"order.json",ids);write(out/"result.json",dict(sha=sha(out/"order.json"),maps=len(bank)))
