"""Registered E90 stages. All native data open through a two-bank SHA allowlist."""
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
def split():
    assert sha(OUT/"split.json")==read("split-sha.json")["split"];return read("split.json")
def outcome(case,e,act):
    return dict(name=case[2].title,bank=case[0],family=case[1],steps=e.steps,status=e.status.name,
                success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,moves="".join(map(str,act)))
def ride(case,weight,mode,seed=None):
    net=cached(weight);actor=Policy(net,mode);e=Environment(case[2]);act=[];hist=[];covered=refused=pairs=0;missing=0.
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=256)
    def decide(v):
        x,b,ok=actor.inputs(v)
        with torch.no_grad():logits=net(torch.from_numpy(x),torch.from_numpy(b))
        if rng is None:return int(logits.argmax()),None,ok
        prob=(logits/.45).softmax(-1).numpy().astype(float);return prob/prob.sum(),(x,b),ok
    while e.status is Status.RUNNING:
        action,z,ok=decide(BlindView.observe(e.view));covered+=ok[0];refused+=ok[1];missing+=ok[2];pairs+=ok[3]
        if rng is not None:action=int(rng.choice(8,p=action));hist.append((*z,action))
        act.append(action);e.step(MOVES[action])
    return dict(**outcome(case,e,act),covered=covered,zero_evidence=refused,world_sum=pairs,missing_mass=missing),hist
def eval_job(job):return ride(*job)[0]
def dev(executor,tag,weight,mode="fixed"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    status=Counter();fam=Counter();total=cover=n=zero=world_sum=0;missing=0.
    for v in executor.imap(eval_job,[(case,weight,mode) for case in bank("dev").values()]):
        status[v["status"]]+=1;fam[v["family"]]+=v["success"];total+=v["steps"];cover+=v["covered"];zero+=v["zero_evidence"];world_sum+=v["world_sum"];missing+=v["missing_mass"];n+=1
        append(tag+"-dev.jsonl",v)
    assert n==100
    save(tag+"-score.json",dict(success=status["SUCCESS"],statuses=status,families=fam,steps=total,covered=cover,zero_evidence=zero,world_sum=world_sum,missing_mass=missing,maps=n))
    print(tag,dict(status),flush=True);return status["SUCCESS"]

SOURCE71=R/"results/E-0071/runs"
WEIGHT="b96982b5f67eb51befbbf1802563c4e55ec03f6c10e992fc458146559ccb7557"
def manifest():
    pins={"E-0056":"e578c6955c5ef8ad9e33966cb7bd749b86d2a6f5ae2b53066bdb8af9f2c63235","E-0062":"115702599f53cf022c417113f935fc547a77196cdd09e0a255353d43017ae586","E-0071":"2e79a6f3d24c929fe682a4554bc8d9c8d7f8cff953cfb535e9512d3f0d6988f8","E-0082":"4cd3dd6bad90b2c8baa58c0db9acb91f73a93e6561b2a23a5fff9f3e675738db"}
    omit=set()
    for exp,pin in pins.items():
        f=R/"results"/exp/"runs/split.json";assert sha(f)==pin
        omit.update(sum(json.loads(f.read_bytes()).values(),[]))
    remain=[n for n in bank("T01") if n not in omit]
    perm=[remain[i] for i in np.random.default_rng(90000).permutation(len(remain))]
    sets=dict(oracle=perm[:192],diagnostic=perm[192:320],rl=perm[320:512])
    assert len(set(sum(sets.values(),[])))==512
    assert sha(SOURCE71/"frozen.pt")==WEIGHT
    shutil.copyfile(SOURCE71/"frozen.pt",OUT/"before.pt")
    save("split.json",sets);save("split-sha.json",dict(split=sha(OUT/"split.json"),banks={k:sha(source(k)) for k in SOURCES},frozen_base=WEIGHT,ancestors=pins))
def AM00():
    with pool() as ex:
        for mode in ("old","fixed"):dev(ex,"AM00-"+mode,"before.pt",mode)
    a=rows(SOURCE71/"PL03p-u02-dev.jsonl");b=rows(OUT/"AM00-old-dev.jsonl")
    assert len(a)==len(b)==100 and all(all(x[k]==y[k] for k in ("name","moves","status","steps","refuels","repairs")) for x,y in zip(a,b))
def launch(stage):
    init();assert (D/"evaluation/protocol-review.md").is_file()
    phases=("AM-Mr1","AM01","AM02","AM00","AM03p","AM03","AM04");ix=phases.index(stage)
    if ix:assert (OUT/(phases[ix-1]+"-complete.json")).is_file()
    if stage in ("AM03p","AM03"):torch.cuda.set_per_process_memory_fraction(.06)
    assert not (OUT/(stage+"-started.json")).exists()
    save(stage+"-started.json",dict(time=time.time()))
    try:
        if stage=="AM-Mr1":
            import mathematics
            mathematics.main()
        elif stage in ("AM01","AM02"):
            from diagnostics import AM01,AM02
            if stage=="AM01":manifest();AM01()
            else:AM02()
        elif stage=="AM00":AM00()
        else:
            import learn
            getattr(learn,stage)()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");launch(parser.parse_args().stage)
