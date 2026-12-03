"""Registered E82 stages. Native levels are loaded from exactly two SHA-pinned banks."""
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
WEIGHT="cce69ce604b01a03e777de89dc0eb09b55a0a6f062254a31e6bff26479bbb834"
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
def manifest():
    pins={"E-0056":"e578c6955c5ef8ad9e33966cb7bd749b86d2a6f5ae2b53066bdb8af9f2c63235","E-0062":"115702599f53cf022c417113f935fc547a77196cdd09e0a255353d43017ae586","E-0071":"2e79a6f3d24c929fe682a4554bc8d9c8d7f8cff953cfb535e9512d3f0d6988f8"}
    omit=set()
    for exp,pin in pins.items():
        p=R/"results"/exp/"runs/split.json";assert sha(p)==pin
        omit.update(sum(json.loads(p.read_bytes()).values(),[]))
    remain=[n for n in bank("T01") if n not in omit]
    perm=[remain[i] for i in np.random.default_rng(82000).permutation(len(remain))]
    sets=dict(pilot=perm[:32],fit=perm[32:392],diagnostic=perm[392:520],rl=perm[520:776])
    assert len(set(sum(sets.values(),[])))==776
    save("split.json",sets);save("split-sha.json",dict(split=sha(OUT/"split.json"),banks={k:sha(source(k)) for k in SOURCES},frozen_base=WEIGHT,ancestors=pins))
def split():
    assert sha(OUT/"split.json")==read("split-sha.json")["split"];return read("split.json")
def outcome(case,e,act):
    return dict(name=case[2].title,bank=case[0],family=case[1],steps=e.steps,status=e.status.name,
                success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs,moves="".join(map(str,act)))
def reward(r):
    return r["success"]+.04*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)
def ride(case,weight,mode,seed=None):
    net=cached(weight);policy=Policy(net,mode);scene=Environment(case[2]);act=[];hist=[]
    rng=np.random.default_rng(seed) if seed is not None else None
    cover=different=adopted=miss_ns=0
    @lru_cache(maxsize=256)
    def decide(v):
        nonlocal miss_ns
        t=time.perf_counter_ns()
        b,opts,info=policy.features(v)
        a,x=opts[mode] if mode!="base" else (b,None)
        g=net(torch.from_numpy(x)).detach().item() if b!=a else 0
        miss_ns+=time.perf_counter_ns()-t
        return b,a,x,g,int(info is not None)
    while scene.status is Status.RUNNING:
        b,a,x,g,ok=decide(BlindView.observe(scene.view));cover+=ok
        take=False
        if b!=a:
            different+=1
            take=g>0 if rng is None else bool(rng.random()<1/(1+np.exp(-g/.18)))
            if rng is not None:hist.append((x,int(take)))
        action=a if take else b;adopted+=take
        act.append(action);scene.step(MOVES[action])
    stat=decide.cache_info()
    return dict(**outcome(case,scene,act),covered=cover,disagreements=different,switched=adopted,
                cache_misses=stat.misses,compute_ns=miss_ns),hist
def eval_job(job):return ride(*job)[0]
def dev(ex,tag,weight,mode="long"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    status=Counter();fam=Counter();total=Counter()
    for v in ex.imap(eval_job,[(case,weight,mode) for case in bank("dev").values()]):
        status[v["status"]]+=1;fam[v["family"]]+=v["success"]
        total.update({k:v[k] for k in ("steps","covered","disagreements","switched","cache_misses","compute_ns")})
        append(tag+"-dev.jsonl",v)
    assert sum(status.values())==100
    save(tag+"-score.json",dict(success=status["SUCCESS"],statuses=status,families=fam,maps=100,**total))
    print(tag,dict(status),flush=True);return status["SUCCESS"]
def OP01():
    manifest();torch.manual_seed(82000);net=Model()
    assert sha(OLD/"frozen.pt")==WEIGHT
    net.base.load_state_dict(torch.load(OLD/"frozen.pt",weights_only=True,map_location="cpu"))
    net.eval();policy=Policy(net);records=[];cases=bank("T01")
    for n in split()["pilot"]:
        c=cases[n];env=Environment(c[2]);moves=[];times=[]
        @lru_cache(maxsize=256)
        def baseline(v):return policy.features(v,("base",))[0]
        while env.status is Status.RUNNING:
            v=BlindView.observe(env.view);i=env.steps
            if len(times)<12 and (i<3 or i%8==0):
                tic=time.perf_counter_ns();b,_,trees=policy.features(v,("long",),True)
                dt=(time.perf_counter_ns()-tic)/1e6
                times.append(dict(step=i,ms=dt,worlds=0 if trees is None else len(trees["long"].u)))
            else:b=baseline(v)
            moves.append(b);env.step(MOVES[b])
        rec=dict(**outcome(c,env,moves),measurements=times);append("OP01-pilot.jsonl",rec);records.extend(times)
    ms=[x["ms"] for x in records];p95=float(np.percentile(ms,95));cap=2 if p95>180 else 4 if p95>80 else 6
    save("OP01-cost.json",dict(n=len(ms),mean=float(np.mean(ms)),p50=float(np.median(ms)),p95=p95,max=max(ms),cap=cap,covered=sum(x["worlds"]>0 for x in records)))
    assert p95<=500,"registered cost limit exceeded"
    net.cap.fill_(cap);checkpoint(net,"before.pt")
def OP00():
    with pool() as ex:
        for mode in ("base","long"):dev(ex,"OP00-"+mode,"before.pt",mode)
    a=rows(OLD/"DS03-u08-dev.jsonl");b=rows(OUT/"OP00-base-dev.jsonl")
    assert len(a)==len(b)==100 and all(all(x[k]==y[k] for k in ("name","moves","status","steps","refuels","repairs")) for x,y in zip(a,b))
def launch(stage):
    init();assert (D/"evaluation/protocol-review.md").is_file()
    phases=("OP-M","OP01","OP00","OP02d","OP02s","OP03p","OP03","OP04")
    ix=phases.index(stage)
    if ix:assert (OUT/(phases[ix-1]+"-complete.json")).is_file()
    if stage in ("OP02s","OP03p","OP03"):torch.cuda.set_per_process_memory_fraction(.06)
    assert not (OUT/(stage+"-started.json")).exists()
    save(stage+"-started.json",dict(time=time.time()))
    try:
        if stage=="OP-M":
            import mathematics
            mathematics.main()
        elif stage in ("OP01","OP00"):globals()[stage]()
        elif stage=="OP02d":
            import forks
            forks.OP02d()
        else:
            import learn
            getattr(learn,stage)()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");launch(parser.parse_args().stage)
