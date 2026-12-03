"""Native E44 drivers. Data paths are closed over three explicit splits."""
import argparse
from collections import Counter
from functools import lru_cache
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
R=D.parents[1]
OUT=D/"runs"/"registered"
sys.path[:0]=[str(D),str(R/"results/E-0018"),str(R)]
import numpy as np
import torch
from maze.environment import Environment,Status
from maze.levels import Level
from policy import MOVES,BlindView
from policy_impl import Model,Policy
from guard_base import GuardedPolicy

SOURCES={
"T00":("results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
"T01":("results/E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
"dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
"G05":("results/E-0021/conditional/runs/dagger-frozen.pt","a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
"ref":("results/E-0021/conditional/runs/G05-u12-dev.jsonl","ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source(key):
    path,digest=SOURCES[key]
    p=R/path
    assert sha(p)==digest,key
    return p


def readlines(p):
    return [json.loads(v) for v in Path(p).read_bytes().splitlines()]


def read(n):
    return json.loads((OUT/n).read_bytes())


def save(n,data):
    p=OUT/n
    temp=p.with_name(p.name+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(p)


def append(n,row):
    with (OUT/n).open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def bank(key):
    assert key in ("T00","T01","dev")
    return {r["name"]:(key,r["family"],Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))) for r in readlines(source(key))}


def checkpoint(net,name):
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},OUT/name)


def load(name,device="cpu"):
    net=Model().to(device)
    net.load_state_dict(torch.load(OUT/name,map_location=device,weights_only=True))
    return net.eval()


def init():
    torch.set_num_threads(1)


@lru_cache(maxsize=2)
def cached(name):
    return load(name)


def split():
    assert sha(OUT/"split.json")==read("split-sha.json")["sha256"]
    return read("split.json")


def manifest():
    datasets={k:sha(source(k)) for k in SOURCES}
    groups={}
    for j,key in enumerate(("T00","T01")):
        names=list(bank(key))
        ordered=[names[i] for i in np.random.default_rng(44000+j).permutation(len(names))]
        a,b,c=(500,60,128) if j==0 else (3000,100,384)
        groups[key]={"fit":ordered[:a],"diagnostic":ordered[a:a+b],"rl":ordered[a+b:a+b+c]}
    save("split.json",groups)
    save("split-sha.json",dict(sha256=sha(OUT/"split.json"),sources=datasets))


def result(case,e,act):
    return dict(bank=case[0],family=case[1],name=case[2].title,status=e.status.name,
                steps=e.steps,success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,
                moves="".join(map(str,act)))


def baseline(case,samples=False,rng=None):
    e=Environment(case[2])
    policy=lru_cache(maxsize=192)(GuardedPolicy(cached("before.pt").legacy)) if rng is None else None
    views=[]; act=[]
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view)
        if samples: views.append(v)
        if policy:
            a=MOVES.index(policy(v))
        else:
            legal=[(i,max(abs(v.dx-dx),abs(v.dy-dy))) for i,m in enumerate(MOVES)
                   for dx,dy in [m.value] if "#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx])]
            if not legal: legal=[(0,0)]
            subset=legal if rng.random()<.35 else [p for p in legal if p[1]==min(x[1] for x in legal)]
            a=subset[rng.integers(len(subset))][0]
        act.append(a);e.step(MOVES[a])
    indices=np.linspace(0,len(views)-1,min(len(views),8),dtype=int)
    return result(case,e,act),[(int(i),views[i]) for i in indices]


def collect_job(job):
    key,group,i,case=job
    rng=None if group=="diagnostic" or i%4==0 else np.random.default_rng(44100+i+int(key[-1])*10000)
    rec,snap=baseline(case,True,rng)
    return dict(**rec,group=group,index=i,collector="G05" if rng is None else "walk"),snap


def collect():
    groups=split()
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for key in ("T01","T00"):
            cases=bank(key)
            for grp in ("diagnostic","fit"):
                names=groups[key][grp]
                for s in range(0,len(names),50):
                    filename=f"JM01b-{key}-{grp}-{s:04}.pkl.gz"
                    if (OUT/filename).is_file(): continue
                    jobs=[(key,grp,i,cases[names[i]]) for i in range(s,min(s+50,len(names)))]
                    rows=list(pool.imap(collect_job,jobs,chunksize=1))
                    temp=OUT/(filename+".tmp")
                    with gzip.open(temp,"wb",compresslevel=2) as f: pickle.dump(rows,f)
                    temp.replace(OUT/filename)
                    for rec,snaps in rows: append("JM01b-trips.jsonl",dict(**rec,snapshots=[i for i,_ in snaps]))
                    append("JM01b-shards.jsonl",dict(file=filename,sha256=sha(OUT/filename),maps=len(rows)))
                    print(key,grp,s+len(rows),flush=True)


def ride(case,net,mode,seed=None):
    policy=Policy(net,mode)
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=192)
    def decide(v):
        z=policy.inputs(v)
        with torch.no_grad():
            logits=net(*(torch.from_numpy(a) for a in z))
            if rng is None: return int(logits.argmax()),None
            p=(logits/.65).softmax(-1).numpy().astype(float)
            return p/p.sum(),z
    e=Environment(case[2])
    act=[];hist=[]
    while e.status is Status.RUNNING:
        action,z=decide(BlindView.observe(e.view))
        if rng is not None:
            action=int(rng.choice(8,p=action))
            hist.append((*z,action))
        act.append(action);e.step(MOVES[action])
    return result(case,e,act),hist


def dev_job(job):
    case,weight,mode=job
    return ride(case,cached(weight),mode)[0]


def dev(pool,tag,weight,mode="joint"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    counts=Counter();fam=Counter()
    for rec in pool.imap(dev_job,[(c,weight,mode) for c in bank("dev").values()]):
        append(tag+"-dev.jsonl",rec)
        counts[rec["status"]]+=1;fam[rec["family"]]+=rec["success"]
    save(tag+"-score.json",dict(success=counts["SUCCESS"],statuses=dict(counts),families=dict(fam)))
    print(tag,dict(counts),flush=True)
    return counts["SUCCESS"]


def initial():
    manifest()
    torch.manual_seed(44000)
    net=Model()
    net.legacy.load_state_dict(torch.load(source("G05"),weights_only=True,map_location="cpu"))
    checkpoint(net,"before.pt")
    with mp.get_context("spawn").Pool(3,initializer=init) as pool:
        dev(pool,"JM00b","before.pt")
    reference={r["name"]:r for r in readlines(source("ref"))}
    match=["status","steps","moves","refuels","repairs"]
    mismatches=[r["name"] for r in readlines(OUT/"JM00b-dev.jsonl") if any(r[k]!=reference[r["name"]][k] for k in match)]
    save("JM00b-match.json",dict(mismatches=mismatches,matched=100-len(mismatches)))
    assert not mismatches


def launch(stage):
    init()
    if stage in ("JM02r1","JM03","JM04p","JM04"):
        torch.cuda.set_per_process_memory_fraction(.075)  # 307 MiB of allocator memory, plus driver context.
    assert not (OUT/(stage+"-started.json")).exists(),stage
    save(stage+"-started.json",dict(phase=stage,time=time.time()))
    try:
        if stage=="JM00b": initial()
        elif stage=="JM01b": collect()
        else:
            import learn
            getattr(learn,stage)()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()))
        raise
    save(stage+"-complete.json",dict(time=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("JM00b","JM01b","JM02r1","JM02d","JM03","JM04p","JM04","JM05"))
    launch(parser.parse_args().stage)
