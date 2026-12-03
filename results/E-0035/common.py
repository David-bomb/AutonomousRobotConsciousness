"""Explicit train/dev inputs and common tensor packing."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import (HERE,ROOT,Z,L,I02,ZWEIGHTS,INF,PAIR,TIE,Model,Policy,Snapshot,
                         MOVES,OFFSETS,BlindView,known_graph)
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs";DATA=Z/"runs/Z01d"
TRAIN=ROOT/"results/E-0020/train-extra/train.jsonl";DEV=ROOT/"results/E-0018/data/dev.jsonl"
BANK={TRAIN:"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
GREF=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
def bank(p):
    assert sha(p)==BANK[p]
    return lines(p)
def split():
    assert sha(DATA/"split.json")=="86c93dad6f2b30b90f22f72e8d754477c90b693ccc55734dc7506497f993fe89"
    assert sha(DATA/"ready.json")=="183c6f9a5fe9b4774f8bfe7028fd4eade0b3dcb4ee98a9d7bbb42309a647ce01"
    return read(DATA/"split.json")

def codes():
    files=[HERE/n for n in ("policy_impl.py","common.py","labels.py","train.py","runs.py","protocol.md","hypothesis.md","review-response.md")]
    files += [L/"learned.cpp",L/"learned.dll",L.parent/"frontier/frontier.cpp",
              ROOT/"results/E-0020/spatial/spatial.cpp",Z/"policy_impl.py",Z/"route_base.py",ZWEIGHTS,I02,
              ROOT/"results/E-0018/policy.py",*(ROOT/"maze"/(n+".py") for n in ("grid","levels","environment","interface","memory"))]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()}
def init(path=None):
    torch.set_num_threads(1);torch.manual_seed(35002);net=Model()
    if path:net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net
def gpu():
    torch.set_num_threads(1);prop=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,.45*2**30/prop.total_memory))
    torch.cuda.reset_peak_memory_stats()

def env_for(c):
    return Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))

def pack(items):
    b=len(items);f=max(len(x[0]) for x in items);q=max(len(x[1]) for x in items)
    pp=np.zeros((b,f,PAIR),np.float32);prefix=np.full((b,q,9,f),INF,np.float32)
    tie=np.zeros((b,q,8,TIE),np.float32);mask=np.zeros((b,q,8),bool)
    bits=np.zeros((b,q),np.uint8);truth=np.full((b,f),-1,np.float32)
    actual=np.zeros((b,q),bool)
    for i,(p,d,t,m,y,dist,real) in enumerate(items):
        n,j=len(p),len(d);pp[i,:n]=p
        prefix[i,:j,:,:n]=np.where(d>=30000,INF,d)
        tie[i,:j]=t;mask[i,:j]=m;bits[i,:j]=y
        truth[i,:n]=dist;actual[i,:j]=real
    return tuple(torch.from_numpy(a).cuda() for a in (pp,prefix,tie,mask,bits,truth,actual))

def pilot(net,before,after,pars):
    return dict(weight=max(float((p.detach()-v).abs().max()) for p,v in zip(net.parameters(),pars)),
          probability=float((before-after).abs().max()),changed=int((before.argmax(-1)!=after.argmax(-1)).sum()),
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
          gpu=torch.cuda.get_device_name())
