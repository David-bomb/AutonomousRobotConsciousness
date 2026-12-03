"""Registered train/dev runners for PH. No implicit benchmark or test split."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=HERE/"runs"
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import destination,locations,wave
from maze.levels import Level
from policy_impl import Model,Policy,BlindView,MOVES,path_features
from guard_base import GuardedPolicy
import numpy as np
import torch


FILES={
    "T00":("results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "T01":("results/E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
    "dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
    "G05":("results/E-0021/conditional/runs/dagger-frozen.pt","a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
    "ref":("results/E-0021/conditional/runs/G05-u12-dev.jsonl","ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(key):
    f,v=FILES[key]
    path=ROOT/f
    assert sha(path)==v,key
    return path


def save(name,value):
    (DATA/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def append(name,value):
    with (DATA/name).open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")


def entries(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def obj(name):
    return json.loads((DATA/name).read_text(encoding="utf-8"))


def bank(key):
    if key not in ("T00","T01","dev"):
        raise ValueError(key)
    rows={}
    for r in entries(checked(key)):
        level=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
        rows[level.title]=(key,r["family"],level)
    assert len(rows)=={"T00":3000,"T01":8000,"dev":100}[key]
    return rows


def weights(net,name):
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},DATA/name)


def load(name,device="cpu"):
    net=Model().to(device)
    net.load_state_dict(torch.load(DATA/name,weights_only=True,map_location=device))
    return net.eval()


def make_split():
    split={}
    for k in ("T00","T01"):
        names=list(bank(k))
        rng=np.random.default_rng(40000+int(k[-1]))
        pick=[names[i] for i in rng.permutation(len(names))[:1024]]
        split[k]=dict(pilot=pick[:32],fit=pick[32:432],diagnostic=pick[432:512],rl=pick[512:])
        assert len(set(pick))==1024
    save("split.json",split)
    save("split-sha.json",dict(sha256=sha(DATA/"split.json"),hashes={k:FILES[k][1] for k in ("T00","T01","dev")}))
    return split


def get_split():
    assert sha(DATA/"split.json")==obj("split-sha.json")["sha256"]
    return obj("split.json")


def result(case,env,actions):
    key,fam,lvl=case
    return dict(name=lvl.title,bank=key,family=fam,status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,
                repairs=env.repairs,moves="".join(map(str,actions)))


def base_ride(case,net,keep_views=False):
    env=Environment(case[2])
    guard=GuardedPolicy(net.legacy)
    decide=lru_cache(maxsize=256)(guard)
    seq,views=[],[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        if keep_views:
            views.append(v)
        a=MOVES.index(decide(v))
        seq.append(a)
        env.step(MOVES[a])
    return result(case,env,seq),views


def init_worker():
    global local_model,local_file
    torch.set_num_threads(1)
    local_model=None
    local_file=None


def cached(name):
    global local_model,local_file
    if name!=local_file:
        local_model=load(name)
        local_file=name
    return local_model


def label_map(job):
    case,group=job
    net=cached("before.pt")
    row,views=base_ride(case,net,True)
    grid=case[2].grid
    dists=[{p:d for p,d,_ in wave(grid,locations(grid,k))} for k in "FR"]
    feat,correct,metas,info=[],[],[],[]
    for ix in np.linspace(0,len(views)-1,min(12,len(views)),dtype=int):
        v=views[ix]
        f,m=path_features(v,-1)
        ds=(v.fuel_distance,v.repair_distance)
        labels=np.zeros((2,8),bool)
        for k,r in enumerate(ds):
            assert r==dists[k].get(v.position)
            if r is not None and r>0:
                for a,mv in enumerate(MOVES):
                    dest=destination(grid,v.position,mv)
                    labels[k,a]=dest is not None and dists[k].get(dest)==r-1
                assert labels[k].any()
        feat.append(f); correct.append(labels); metas.append(m)
        info.append(dict(step=int(ix),position=v.position,readings=ds))
    return dict(**row,group=group),np.array(feat),np.array(correct),np.array(metas),info


def collect():
    split=get_split()
    for key in ("T00","T01"):
        cases=bank(key)
        for group in ("fit","diagnostic"):
            jobs=[(cases[n],group) for n in split[key][group]]
            xs,ys,ms=[],[],[]
            with multiprocessing.get_context("spawn").Pool(4,initializer=init_worker) as pool:
                for row,x,y,m,index in pool.imap(label_map,jobs,chunksize=1):
                    append("PH01-trips.jsonl",row)
                    for observation in index:
                        append("PH01-index.jsonl",dict(name=row["name"],bank=key,group=group,**observation))
                    xs.append(x); ys.append(y); ms.append(m)
            path=DATA/f"PH01-{key}-{group}.npz"
            np.savez_compressed(path,features=np.concatenate(xs),labels=np.concatenate(ys),meta=np.concatenate(ms))
            append("PH01-shards.jsonl",dict(file=path.name,bank=key,group=group,maps=len(xs),snapshots=sum(map(len,xs)),sha256=sha(path)))
            print("PH01",key,group,len(xs),flush=True)


def ride(case,net,ablate=False,seed=None):
    policy=Policy(net)
    env=Environment(case[2])
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=256)
    def decide(v):
        z,m=policy.inputs(v)
        with torch.no_grad():
            logits=net(*(torch.as_tensor(t) for t in z),ablate=ablate)
            if rng is None:
                return z,m,int(logits.argmax()),None
            probs=(logits/.65).softmax(-1).numpy().astype(float)
            return z,m,None,probs/probs.sum()
    seq,history=[],[]
    counters=Counter()
    while env.status is Status.RUNNING:
        z,m,a,pr=decide(BlindView.observe(env.view))
        if rng is not None:
            a=int(rng.choice(8,p=pr))
            history.append((*z,a))
        seq.append(a)
        counters["tight"]+=int(m[10])
        counters["general_pair"]+=int(m[9]>0)
        counters["general_no_pair"]+=int(not m[10] and m[9]==0)
        counters["eligible_target"]+=int(z[-1]>=0)
        env.step(MOVES[a])
    return dict(**result(case,env,seq),counter=dict(counters)),history


def dev_job(job):
    case,file,ablate=job
    return ride(case,cached(file),ablate=ablate)[0]


def evaluate(cases,file,tag,ablate=False):
    assert not (DATA/(tag+"-dev.jsonl")).exists()
    stats,family,counters=Counter(),Counter(),Counter()
    jobs=[(c,file,ablate) for c in cases.values()]
    with multiprocessing.get_context("spawn").Pool(3,initializer=init_worker) as pool:
        for row in pool.imap(dev_job,jobs):
            append(tag+"-dev.jsonl",row)
            stats[row["status"]]+=1
            family[row["family"]]+=row["success"]
            counters.update(row["counter"])
    out=dict(success=stats["SUCCESS"],statuses=dict(stats),families=dict(family),counters=dict(counters))
    save(tag+"-score.json",out)
    print(tag,out,flush=True)
    return out["success"]


def pilot_map(case):
    return base_ride(case,cached("before.pt"))[0]


def initial():
    split=make_split()
    torch.manual_seed(40000)
    net=Model()
    net.legacy.load_state_dict(torch.load(checked("G05"),weights_only=True,map_location="cpu"))
    weights(net,"before.pt")
    evaluate(bank("dev"),"before.pt","PH00")
    ref={r["name"]:r for r in entries(checked("ref"))}
    fields=("status","steps","moves","refuels","repairs")
    mismatch=[r["name"] for r in entries(DATA/"PH00-dev.jsonl") if any(r[k]!=ref[r["name"]][k] for k in fields)]
    save("PH00-match.json",dict(matched=100-len(mismatch),mismatches=mismatch))
    assert not mismatch
    for key in ("T00","T01"):
        cases=bank(key)
        with multiprocessing.get_context("spawn").Pool(4,initializer=init_worker) as pool:
            for row in pool.imap(pilot_map,[cases[n] for n in split[key]["pilot"]]):
                append("PH00-pilot.jsonl",row)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("PH00","PH01","PH02","PH03","PH04","PH05"))
    stage=parser.parse_args().stage
    assert (DATA/"PH-MATH-result.json").exists() and (HERE/"evaluation/protocol-review.md").exists()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (DATA/(stage+"-started.json")).open("x",encoding="utf-8") as f:
        source=[*HERE.glob("*.py"),HERE/"path_kernel.cpp",HERE/"path_kernel.dll"]
        json.dump(dict(start=time.time(),code={p.name:sha(p) for p in source},torch=str(torch.__version__),
           numpy=np.__version__,python=sys.version,inputs={k:v[1] for k,v in FILES.items()}),f)
    try:
        if stage in ("PH02","PH03","PH04"):
            gpu=torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,.45*1024**3/gpu.total_memory))
            save(stage+"-gpu.json",dict(device=gpu.name,limit=int(.45*1024**3)))
        if stage=="PH00":
            initial()
        elif stage=="PH01":
            collect()
        elif stage=="PH05":
            evaluate(bank("dev"),"frozen.pt","PH05",ablate=True)
            from train import diagnose
            diagnose(load("frozen.pt"),"PH05",ablate=True)
        else:
            from train import fit,reinforce
            if stage=="PH02":
                fit()
            else:
                reinforce(stage)
        save(stage+"-complete.json",dict(end=time.time()))
    except BaseException:
        save(stage+"-failed.json",dict(end=time.time(),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
