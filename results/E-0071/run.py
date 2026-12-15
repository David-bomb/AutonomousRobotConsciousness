"""Registered E71 stages. All native data open through a two-bank SHA allowlist."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
D=Path(__file__).resolve().parent
R=D.parents[1];OUT=D/"runs";OLD=R/"results/E-0056/runs"
sys.path[:0]=[str(D),str(R/"results/E-0018"),str(R)]
import numpy as np
import torch
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Model, Policy

SOURCES={"T01":("results/E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
         "dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
OLD_SPLIT="e578c6955c5ef8ad9e33966cb7bd749b86d2a6f5ae2b53066bdb8af9f2c63235"
OLD_TRIPS="f9b7af7c9677f8a7dced2737a5dd43b41901890893bc2c8bbf93c77131422746"
OLD_WEIGHTS="cce69ce604b01a03e777de89dc0eb09b55a0a6f062254a31e6bff26479bbb834"
LABELS=R/"results/E-0041/runs/Y01L/labels.jsonl"
LABEL_SHA="87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(k):
    rel,s=SOURCES[k];p=R/rel;assert sha(p)==s;return p
def rows(p):return [json.loads(v) for v in Path(p).read_bytes().splitlines()]
def read(n):return json.loads((OUT/n).read_bytes())
def save(n,obj):
    tmp=OUT/(n+".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(OUT/n)
def append(n,obj):
    with (OUT/n).open("a",encoding="utf-8") as f:f.write(json.dumps(obj,allow_nan=False)+"\n")
def init():torch.set_num_threads(1)
def pool():return mp.get_context("spawn").Pool(4,initializer=init)
def checkpoint(net,n):torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},OUT/n)
def load(n,device="cpu"):
    m=Model().to(device);m.load_state_dict(torch.load(OUT/n,map_location=device,weights_only=True));return m.eval()
@lru_cache(maxsize=3)
def cached(n):return load(n)
def bank(k):
    return {r["name"]:(k,r["family"],Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))) for r in rows(source(k))}
def labels():
    assert sha(LABELS)==LABEL_SHA
    return {v["name"]:v for v in rows(LABELS)}
def manifest():
    assert sha(OLD/"split.json")==OLD_SPLIT and sha(OLD/"DS01-trips.jsonl")==OLD_TRIPS and sha(OLD/"frozen.pt")==OLD_WEIGHTS
    assert sha(LABELS)==LABEL_SHA
    src=json.loads((OLD/"split.json").read_bytes());names=list(bank("T01"))
    e62=R/"results/E-0062/runs";pins=json.loads((e62/"split-sha.json").read_bytes())
    assert sha(e62/"split.json")==pins["split"]
    used=set(sum(src.values(),[]))|set(json.loads((e62/"split.json").read_bytes())["rl"])
    rem=[n for n in names if n not in used]
    assert len(used)==2800 and len(names)==8000
    perm=[rem[i] for i in np.random.default_rng(71000).permutation(len(rem))]
    chosen=dict(fit=src["fit"][:500],diagnostic=src["diagnostic"],oracle=perm[:480],rl=perm[480:736])
    assert len(set(sum(chosen.values(),[])))==1396
    save("split.json",chosen);save("split-sha.json",dict(split=sha(OUT/"split.json"),banks={k:sha(source(k)) for k in SOURCES},
         frozen_base=OLD_WEIGHTS,labels=LABEL_SHA,source_trips=OLD_TRIPS,source_split=OLD_SPLIT,prior_rl=pins["split"]))
def split():
    assert sha(OUT/"split.json")==read("split-sha.json")["split"];return read("split.json")
def outcome(case,e,act):
    return dict(name=case[2].title,bank=case[0],family=case[1],steps=e.steps,status=e.status.name,
                success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,moves="".join(map(str,act)))
def ride(case,weight,mode,seed=None):
    net=cached(weight);actor=Policy(net,mode);e=Environment(case[2]);act=[];hist=[];covered=refused=pairs=0
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=256)
    def decide(v):
        x,b,ok=actor.inputs(v)
        with torch.no_grad():logits=net(torch.from_numpy(x),torch.from_numpy(b))
        if rng is None:return int(logits.argmax()),None,ok
        prob=(logits/.75).softmax(-1).numpy().astype(float);return prob/prob.sum(),(x,b),ok
    while e.status is Status.RUNNING:
        action,z,ok=decide(BlindView.observe(e.view));covered+=ok[0];refused+=ok[1];pairs+=ok[2]
        if rng is not None:action=int(rng.choice(8,p=action));hist.append((*z,action))
        act.append(action);e.step(MOVES[action])
    return dict(**outcome(case,e,act),covered=covered,zero_evidence=refused,world_sum=pairs),hist
def eval_job(job):return ride(*job)[0]
def dev(executor,tag,weight,mode="full"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    status=Counter();fam=Counter();total=cover=n=zero=world_sum=0
    for v in executor.imap(eval_job,[(case,weight,mode) for case in bank("dev").values()]):
        status[v["status"]]+=1;fam[v["family"]]+=v["success"];total+=v["steps"];cover+=v["covered"];zero+=v["zero_evidence"];world_sum+=v["world_sum"];n+=1
        append(tag+"-dev.jsonl",v)
    assert n==100
    save(tag+"-score.json",dict(success=status["SUCCESS"],statuses=status,families=fam,steps=total,covered=cover,zero_evidence=zero,world_sum=world_sum,maps=n))
    print(tag,dict(status),flush=True);return status["SUCCESS"]
def PL00():
    torch.manual_seed(71000);net=Model()
    assert sha(OLD/"frozen.pt")==OLD_WEIGHTS
    net.base.load_state_dict(torch.load(OLD/"frozen.pt",weights_only=True,map_location="cpu"))
    checkpoint(net,"before.pt")
    with pool() as ex:
        for mode in ("base","full"):dev(ex,"PL00-"+mode,"before.pt",mode)
    a=rows(OLD/"DS03-u08-dev.jsonl");b=rows(OUT/"PL00-base-dev.jsonl")
    assert len(a)==len(b)==100 and all(all(x[k]==y[k] for k in ("name","moves","status","steps","refuels","repairs")) for x,y in zip(a,b))
def launch(stage):
    init();assert (D/"evaluation/protocol-review.md").is_file()
    phases=("PL-M","PL01","PL00","PL02d","PL02s","PL03p","PL03","PL04")
    ix=phases.index(stage)
    if ix:assert (OUT/(phases[ix-1]+"-complete.json")).is_file()
    if stage in ("PL02s","PL03p","PL03"):torch.cuda.set_per_process_memory_fraction(.06)
    assert not (OUT/(stage+"-started.json")).exists()
    save(stage+"-started.json",dict(time=time.time()))
    try:
        if stage=="PL-M":
            import mathematics
            mathematics.main()
        elif stage=="PL01":
            manifest()
            import learn
            learn.PL01()
        elif stage=="PL00":PL00()
        else:
            import learn
            getattr(learn,stage)()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");launch(parser.parse_args().stage)
