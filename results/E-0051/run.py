"""Native E51 drivers. Data paths are closed over three explicit splits."""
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
OUT=D/"runs"
sys.path[:0]=[str(D),str(R/"results/E-0018"),str(R)]
import numpy as np
import torch
from maze.environment import Environment,Status
from maze.levels import Level
from policy import MOVES,BlindView
from policy_impl import Model,Policy
import maps_base as e44

SOURCES={
"T00":("results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
"T01":("results/E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
"dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
"G05":("results/E-0021/conditional/runs/dagger-frozen.pt","a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
"ref":("results/E-0021/conditional/runs/G05-u12-dev.jsonl","ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44")}


SOURCES.update({"E44":("results/E-0044/runs/registered/frozen.pt","707dab985a4d7b9dd47673f519a859e154fbe538fadb15a01d3427e2e867b25e"),
"ref44":("results/E-0044/runs/registered/JM04p-u02-dev.jsonl","e7daef0518501290d288924937383521d1044b9d901a0563024bb88b54aaa634"),
"split44":("results/E-0044/runs/registered/split.json","14ff8363a4b1e56ce3e90551591969016c1331eb240e47495a09b5be0d5cf84a"),
"trips44":("results/E-0044/runs/registered/JM01b-trips.jsonl","8a4162dd930abc4c3e8d5107f5dd92d505255fcea47a498b559d920cec781145")})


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
    old=json.loads(source("split44").read_bytes());groups={}
    for j,key in enumerate(("T00","T01")):
        known=set(sum(old[key].values(),[]))
        rest=[n for n in bank(key) if n not in known]
        count=(96,288)[j];order=np.random.default_rng(51000+j).permutation(len(rest))[:count]
        groups[key]={"fit":old[key]["fit"][:(180,600)[j]],"diagnostic":old[key]["diagnostic"],
                     "rl":[rest[i] for i in order]}
    save("split.json",groups)
    save("split-sha.json",dict(sha256=sha(OUT/"split.json"),sources={k:sha(source(k)) for k in SOURCES}))


def outcome(case,env,moves):
    return dict(name=case[2].title,bank=case[0],family=case[1],status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,repairs=env.repairs,refuels=env.refuels,
                moves="".join(map(str,moves)))


def baseline(case,net):
    actor=lru_cache(maxsize=256)(e44.Policy(net.e44))
    e=Environment(case[2]);moves=[]
    while e.status is Status.RUNNING:
        a=MOVES.index(actor(BlindView.observe(e.view)));moves.append(a);e.step(MOVES[a])
    return outcome(case,e,moves)


def ride(case,net,mode,seed=None):
    actor=Policy(net,mode);e=Environment(case[2])
    moves=[];orders=[];counts=Counter()
    rng=np.random.default_rng(seed) if seed is not None else None
    inputs=[];history=Counter()
    @lru_cache(maxsize=256)
    def decision(v):
        pp=actor.prepare(v)
        with torch.inference_mode():
            rs,ac=net.scores(torch.from_numpy(pp.z))
            if rng is None:
                i=int(rs.argmax());return pp,i,int(ac[i].argmax()),None
            rp=(rs/.7).softmax(-1).numpy().astype(float)
            ap=(ac/.7).softmax(-1).numpy().astype(float)
        i=len(inputs);inputs.append((pp.z,pp.plans[:,0].copy()))
        return pp,rp/rp.sum(),ap/ap.sum(-1,keepdims=True),i
    while e.status is Status.RUNNING:
        pp,i,a,idx=decision(BlindView.observe(e.view))
        if rng is not None:
            i=int(rng.choice(len(i),p=i));a=int(rng.choice(8,p=a[i]));history[idx,i,a]+=1
        route=tuple(int(pp.sites[t]) for t in pp.plans[i] if t>=0)
        if orders and orders[-1][0]==route: orders[-1][1]+=1
        else: orders.append([route,1])
        counts["changed_address"]+=int(route[0]!=pp.original)
        counts["no_panel_path"]+=int(pp.no_path)
        counts["original_at_start"]+=int(pp.original_at_start)
        counts["via_two"]+=int(len(route)==3)
        moves.append(a);e.step(MOVES[a])
    return dict(**outcome(case,e,moves),plans=orders,counts=dict(counts)),(inputs,history)


def dev_job(job):
    case,weight,mode=job;net=cached(weight)
    return baseline(case,net) if mode=="E44" else ride(case,net,mode)[0]


def dev(pool,tag,weight,mode="joint"):
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    counts=Counter();fam=Counter();details=Counter();steps=0
    for row in pool.imap(dev_job,[(c,weight,mode) for c in bank("dev").values()]):
        append(tag+"-dev.jsonl",row);counts[row["status"]]+=1;fam[row["family"]]+=row["success"]
        details.update(row.get("counts",{}));steps+=row["steps"]
    save(tag+"-score.json",dict(success=counts["SUCCESS"],statuses=dict(counts),families=dict(fam),
                               counts=dict(details),steps=steps))
    print(tag,dict(counts),flush=True)
    return counts["SUCCESS"]


def PP00():
    assert (OUT/"PP-M-complete.json").is_file()
    manifest();torch.manual_seed(51000)
    net=Model();net.e44.load_state_dict(torch.load(source("E44"),map_location="cpu",weights_only=True))
    checkpoint(net,"before.pt")
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        dev(pool,"PP00-reference","before.pt","E44")
        ref={r["name"]:r for r in readlines(source("ref44"))}
        assert all(all(r[k]==ref[r["name"]][k] for k in ("status","moves","steps","repairs","refuels"))
                   for r in readlines(OUT/"PP00-reference-dev.jsonl"))
        dev(pool,"PP00-before","before.pt")


def replay_job(job):
    from policy_impl import candidates,requirements,resources,legal_actions
    case,rec=job;e=Environment(case[2]);rows=[]
    truth=np.frombuffer("".join(case[2].grid).encode("ascii"),np.uint8).reshape(len(case[2].grid),-1)!=ord("#")
    guard=e44.GuardedPolicy(cached("before.pt").e44.legacy)
    for t,ch in enumerate(rec["moves"]):
        assert e.status is Status.RUNNING
        if t in rec["snapshots"]:
            v=BlindView.observe(e.view);pub=e44.encode(v)
            sites,kind,plans,original,_,_=candidates(v,guard)
            req=requirements(v,pub,truth[None],sites,plans,np.zeros((1,3),np.int32))[0]
            phase=e.steps%2
            alive=(req[:,:,0]>=0)&(req[:,:,1]<=e.fuel)&(req[:,:,2+phase]<=e.health)&legal_actions(v)
            duration=np.where(alive,req[:,:,0],32767)
            good=alive & (duration==duration.min())
            rows.append(dict(step=t,view=v,resource=resources(v,pub),fuel=e.fuel,health=e.health,phase=phase,
                             sites=sites,plans=plans,original=original,alive=alive,good=good,length=req[:,:,0],
                             early=req[:,:,-1],required=req[:,:,1:4]))
        e.step(MOVES[int(ch)])
    result=outcome(case,e,map(int,rec["moves"]))
    assert all(result[k]==rec[k] for k in ("name","steps","moves","status","refuels","repairs"))
    assert len(rows)==len(rec["snapshots"])
    return result,rows


def PP01():
    trips={r["name"]:r for r in readlines(source("trips44"))};groups=split()
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for key in ("T00","T01"):
            cases=bank(key)
            for group in ("fit","diagnostic"):
                names=groups[key][group]
                for s in range(0,len(names),40):
                    rows=list(pool.imap(replay_job,[(cases[n],trips[n]) for n in names[s:s+40]]))
                    tag=f"PP01-{key}-{group}-{s:04}.pkl.gz"
                    with gzip.open(OUT/tag,"wb",compresslevel=2) as f: pickle.dump(rows,f)
                    for r,obs in rows:
                        append("PP01-trips.jsonl",dict(**r,group=group,snapshots=[o["step"] for o in obs]))
                    append("PP01-shards.jsonl",dict(file=tag,sha256=sha(OUT/tag),group=group,bank=key,maps=len(rows)))
                print("PP01",key,group,len(names),flush=True)


def launch(stage):
    init()
    if stage in ("PP02","PP03p","PP03"):torch.cuda.set_per_process_memory_fraction(.075)
    assert not (OUT/(stage+"-started.json")).exists()
    assert (D/"evaluation"/"protocol-review.md").is_file()
    save(stage+"-started.json",dict(time=time.time()))
    try:
        if stage=="PP-M":
            import mathematics
            mathematics.main()
        elif stage in ("PP00","PP01"):globals()[stage]()
        else:
            import learn
            getattr(learn,stage)()
    except Exception:
        save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("PP-M","PP00","PP01","PP02","PP03p","PP03","PP04"))
    launch(parser.parse_args().stage)


