"""E56 native T01 and E18-dev driver. No other dataset is accepted."""
from collections import Counter
from functools import lru_cache
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
D=Path(__file__).resolve().parent
R=D.parents[1];OUT=D/"runs"
sys.path[:0]=[str(D),str(R/"results/E-0018"),str(R)]
import numpy as np
import torch
from maze.environment import Environment,Status
from maze.levels import Level
from policy import MOVES,BlindView
from policy_impl import Model,Policy
from guard_base import GuardedPolicy

SOURCES={"T01":("results/E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
         "dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(key):
    f,h=SOURCES[key];p=R/f
    assert sha(p)==h,key
    return p
def read(n):return json.loads((OUT/n).read_bytes())
def rows(p):return [json.loads(v) for v in Path(p).read_bytes().splitlines()]
def save(n,data):
    p=OUT/n;tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(p)
def append(n,row):
    with (OUT/n).open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
def bank(key):
    assert key in SOURCES
    return {r["name"]:(key,r["family"],Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))) for r in rows(source(key))}
def init():torch.set_num_threads(1)
def checkpoint(net,n):torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},OUT/n)
def load(n,device="cpu"):
    m=Model().to(device);m.load_state_dict(torch.load(OUT/n,weights_only=True,map_location=device));return m.eval()
@lru_cache(maxsize=2)
def cached(n):return load(n)


def manifest():
    names=list(bank("T01"));assert len(names)==8000
    order=[names[i] for i in np.random.default_rng(56000).permutation(len(names))]
    groups=dict(fit=order[:2000],diagnostic=order[2000:2160],rl=order[2160:2544])
    assert len(set(sum(groups.values(),[])))==2544
    save("split.json",groups);save("split-sha.json",dict(sha256=sha(OUT/"split.json"),sources={k:sha(source(k)) for k in SOURCES}))
def split():
    assert sha(OUT/"split.json")==read("split-sha.json")["sha256"]
    return read("split.json")


def outcome(case,e,act):
    return dict(name=case[2].title,bank=case[0],family=case[1],steps=e.steps,status=e.status.name,
                success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,moves="".join(map(str,act)))


def baseline(case,samples=False,rng=None):
    e=Environment(case[2]);act=[];views=[]
    actor=lru_cache(maxsize=256)(GuardedPolicy(cached("before.pt").legacy)) if rng is None else None
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view)
        if samples:views.append(v)
        if actor is not None:a=MOVES.index(actor(v))
        else:
            legal=[(i,max(abs(v.dx-dx),abs(v.dy-dy))) for i,m in enumerate(MOVES) for dx,dy in [m.value]
                   if "#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx])]
            if not legal:legal=[(0,0)]
            subset=legal if rng.random()<.35 else [p for p in legal if p[1]==min(x[1] for x in legal)]
            a=subset[rng.integers(len(subset))][0]
        act.append(a);e.step(MOVES[a])
    idx=np.linspace(0,len(views)-1,min(8,len(views)),dtype=int)
    return outcome(case,e,act),[(int(t),views[t]) for t in idx]


def collect_job(job):
    case,group,i=job
    rng=None if group=="diagnostic" or not i%4 else np.random.default_rng(56100+i)
    row,obs=baseline(case,True,rng)
    return dict(**row,group=group,index=i),obs


def DS01():
    assert (OUT/"DS00-complete.json").is_file()
    names=split();cases=bank("T01")
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for group in ("diagnostic","fit"):
            for start in range(0,len(names[group]),40):
                take=names[group][start:start+40]
                rr=list(pool.imap(collect_job,[(cases[n],group,start+i) for i,n in enumerate(take)]))
                filename=f"DS01-{group}-{start:04}.pkl.gz"
                with gzip.open(OUT/filename,"wb",compresslevel=2) as f:pickle.dump(rr,f)
                for row,snaps in rr:append("DS01-trips.jsonl",dict(**row,snapshots=[t for t,_ in snaps]))
                append("DS01-shards.jsonl",dict(file=filename,sha256=sha(OUT/filename),group=group,maps=len(rr)))
            print("DS01",group,len(names[group]),flush=True)


def ride(case,net,mode,seed=None):
    p=Policy(net,mode);e=Environment(case[2]);act=[];hist=[];counts=Counter()
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=256)
    def decide(v):
        z,stats=p.inputs(v)
        with torch.no_grad():
            logits=net(*(torch.from_numpy(a) for a in z))
            if rng is None:return int(logits.argmax()),None,stats
            prob=(logits/.65).softmax(-1).numpy().astype(float)
            return prob/prob.sum(),z,stats
    while e.status is Status.RUNNING:
        a,z,s=decide(BlindView.observe(e.view))
        if rng is not None:
            a=int(rng.choice(8,p=a));hist.append((*z,a))
        if s is not None:
            witnesses,raw,nodes,bfs=s
            counts["witnesses"]+=witnesses;counts["sat_steps"]+=int(witnesses>0)
            counts["unknown_steps"]+=int(witnesses==0);counts["no_raw"]+=int(not raw)
            counts["recovered"]+=int(not raw and witnesses>0);counts["nodes"]+=nodes;counts["bfs"]+=bfs
        act.append(a);e.step(MOVES[a])
    return dict(**outcome(case,e,act),counts=dict(counts)),hist


def dev_job(job):
    case,weight,mode=job
    return ride(case,cached(weight),mode)[0]


def dev(pool,tag,weight,mode="joint"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    status=Counter();fam=Counter();counts=Counter();n=0
    for row in pool.imap(dev_job,[(c,weight,mode) for c in bank("dev").values()]):
        status[row["status"]]+=1;fam[row["family"]]+=row["success"];counts.update(row["counts"]);n+=row["steps"]
        append(tag+"-dev.jsonl",row)
    save(tag+"-score.json",dict(success=status["SUCCESS"],statuses=dict(status),families=dict(fam),counts=dict(counts),steps=n))
    print(tag,dict(status),flush=True);return status["SUCCESS"]


def DS00():
    assert (OUT/"DS-M-complete.json").is_file()
    manifest();torch.manual_seed(56000);net=Model();checkpoint(net,"before.pt")
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:dev(pool,"DS00","before.pt")


def launch(stage):
    init()
    assert (D/"evaluation/protocol-review.md").is_file()
    if stage in ("DS02g","DS02s-r1","DS03p","DS03"):torch.cuda.set_per_process_memory_fraction(.075)
    assert not (OUT/(stage+"-started.json")).exists()
    save(stage+"-started.json",dict(time=time.time()))
    try:
        if stage=="DS-M":
            import mathematics
            mathematics.main()
        elif stage in ("DS00","DS01"):globals()[stage]()
        else:
            import learn
            getattr(learn,stage.replace("-","_"))()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("DS-M","DS00","DS01","DS02g","DS02d","DS02s-r1","DS03p","DS03","DS04"))
    launch(parser.parse_args().stage)
