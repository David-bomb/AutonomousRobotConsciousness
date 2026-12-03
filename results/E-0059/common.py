import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra
from metric import BlindView,Board,Model,MOVES,OFFSETS
from maze.environment import Environment
from maze.levels import Level

TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
BASE=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
REF=ROOT/"results/E-0020/itinerary/runs/I02/rl-08.jsonl"
ARCH=ROOT/"results/E-0047/runs/J01"
INDEX=ARCH/"index.jsonl"
SPLIT=ARCH/"split.json"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695",
      REF:"8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9",
      INDEX:"13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c",
      SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"}
RUN=HERE/"runs"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def write(path,r):path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


@lru_cache(maxsize=6)
def admitted(path):
    if path not in PINS or sha(path)!=PINS[path]:raise ValueError(("unapproved input",path))
    return path


def initial():
    torch.manual_seed(59001);m=Model()
    m.route.load_state_dict(torch.load(admitted(BASE),map_location="cpu",weights_only=True))
    return m


def output(tag):
    dest=RUN/tag;dest.mkdir(parents=True,exist_ok=False)
    write(dest/"inputs.json",dict(files={p.name:s for p,s in PINS.items()},
                                  code={p.name:sha(p) for p in HERE.glob("*.py")}))
    return dest


def native(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def lock(out):
    db=read(admitted(TRAIN));index=read(admitted(INDEX))
    roles=json.loads(admitted(SPLIT).read_text(encoding="utf-8"))
    assert len(db)==len(index)==len(roles)==8000
    assert all(r["name"]==s["name"] and roles[r["name"]]==s["role"] for r,s in zip(db,index,strict=True))
    split={r:[] for r in ("fit","tune","held","rl")}
    for family in sorted({r["family"] for r in db}):
        for role,n in (("fit",180),("tune",15),("held",20)):
            ids=[i for i,row in enumerate(db) if row["family"]==family and roles[row["name"]]==role]
            ids.sort(key=lambda i:hashlib.sha256(("59001/"+db[i]["name"]).encode()).digest())
            split[role].extend(ids[:n])
            if role=="fit":split["rl"].extend(ids[n:])
    assert [len(split[r]) for r in ("fit","tune","held","rl")]==[1800,150,200,5400]
    assert len(set(sum(split.values(),[])))==7550
    write(out/"split.json",split)
    write(out/"result.json",dict(counts={k:len(v) for k,v in split.items()},hash=sha(out/"split.json")))


def load_split():
    path=RUN/"M-LOCK/split.json"
    expected=json.loads((RUN/"M-LOCK/result.json").read_text(encoding="utf-8"))["hash"]
    if sha(path)!=expected:raise ValueError("split changed")
    return json.loads(path.read_text(encoding="utf-8"))


class Samples:
    def __init__(self):
        self.maps=read(admitted(TRAIN));self.index=read(admitted(INDEX))
        self.arrays=lru_cache(maxsize=512)(self._arrays)
        self.truth=lru_cache(maxsize=256)(self._truth)

    def _arrays(self,i):
        row=self.index[i];path=ARCH/row["observed"]
        if path.parent!=ARCH or sha(path)!=row["xsha"]:raise ValueError("observation archive")
        with np.load(path,allow_pickle=False) as archive:
            return archive["memory"],archive["window"],archive["observation"]

    def _truth(self,i):
        r=self.maps[i];grid=tuple(v.replace("A",".") for v in r["grid"])
        goal="".join(grid).index("B");board=Board(grid,goal)
        ground=dijkstra(board.graph(np.zeros(len(board.start))),indices=board.sites,unweighted=True)
        return board.sites,ground

    def view(self,i,t):
        memory,window,obs=self.arrays(i)
        x,y,dx,dy,f,r,a,m=map(int,obs[t]);codes=np.frombuffer(b"!?#.FRB",np.uint8)
        def lines(grid):return tuple(row.tobytes().decode("ascii") for row in codes[grid])
        return BlindView(lines(memory[t]),lines(window[t]),(x,y),dx,dy,None if f<0 else f,
                         None if r<0 else r,None if a<0 else MOVES[a],None if m<0 else bool(m))


def queries(v,board,truth,targets):
    x,y=v.position;pos=y*board.w+x
    ids=[a for a,(dx,dy) in enumerate(OFFSETS)
         if "#" not in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1])]
    nbs=[pos+int(OFFSETS[a,0])+board.w*int(OFFSETS[a,1]) for a in ids]
    positions=np.array([pos,*nbs,*board.sites[targets]],int)
    gt=truth[targets][:,positions]
    return positions,gt,len(nbs)


def fit_targets(board,truth,pos,rng):
    take=[0]
    for k in (1,2):
        ids=np.flatnonzero(board.types==k)
        if len(ids):take.append(int(ids[truth[ids,pos].argmin()]))
    rest=np.setdiff1d(np.arange(len(board.sites)),take)
    if len(rest):take.extend(rng.choice(rest,min(5-len(take),len(rest)),replace=False).tolist())
    return np.array(take,int)
