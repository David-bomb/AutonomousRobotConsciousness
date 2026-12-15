"""Исполнитель G00,G01d,G01s,G02,G03 со строгим перечнем источников."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E20 = ROOT/"results/E-0020"
sys.path[:0] = [str(HERE),str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from maze.grid import wave
from policy_impl import BlindView, MOVES, OFFSETS, PhysicalNet, Policy, task_geometry
import numpy as np
import torch


OUT = HERE/"runs"
FILES = {"dev": (ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
         "train": (E20/"train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
         "i02": (E20/"itinerary/runs/I02/frozen.pt","2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"),
         "route_src": (E20/"itinerary/policy_impl.py","699f538527294dee81890fc216d015c5416c05f82b37a20a89cc079d35ad31bf")}
J01T_SHA = "fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(key):
    path,expected = FILES[key]
    if sha(path) != expected:
        raise ValueError(f"{key} SHA mismatch")
    return path


def bank(key):
    if key not in {"dev","train"}:
        raise ValueError(key)
    cases = {}
    for s in checked(key).read_text(encoding="utf-8").splitlines():
        row = json.loads(s)
        lvl = Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        cases[lvl.title] = (row["family"],lvl)
    if len(cases) != {"dev":100,"train":3000}[key]:
        raise ValueError("case count")
    return cases


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def append(path,data):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def load(name,device="cpu"):
    net = PhysicalNet().to(device)
    net.load_state_dict(torch.load(OUT/name,weights_only=True,map_location=device))
    return net.eval()


def weights(net,name):
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},OUT/name)


def outcome(env,fam,seq):
    return dict(name=env.level.title,family=fam,status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,
                refuels=env.refuels,repairs=env.repairs,moves="".join(map(str,seq)))


def episode(case,net,rng=None,swap=False,policy_factory=Policy):
    fam,level = case
    env = Environment(level)
    policy = policy_factory(net)
    seq,history,rewards,targets = [],[],[],[]
    changed_targets = changed_moves = 0

    @lru_cache(maxsize=256)
    def choose(view):
        x,base,original,target = policy.inputs(view,swap)
        with torch.no_grad():
            logits = net(torch.from_numpy(x),torch.from_numpy(base))
            a = logits.argmax().item()
            p = None if rng is None else (logits/.65).softmax(-1).numpy().astype(float)
            alt = a
            if original != target:
                xx,bb,_,_ = policy.inputs(view,False)
                alt = net(torch.from_numpy(xx),torch.from_numpy(bb)).argmax().item()
        return x,base,a,p,original,target,alt

    while env.status is Status.RUNNING:
        x,b,a,p,original,target,alt = choose(BlindView.observe(env.view))
        if rng is not None:
            a = int(rng.choice(8,p=p/p.sum()))
            history.append((x,b))
        changed_targets += original != target
        changed_moves += a != alt and original != target
        f,r = env.refuels,env.repairs
        env.step(MOVES[a])
        seq.append(a)
        targets.append(target)
        if rng is not None:
            rewards.append(-.002 + (env.status is Status.SUCCESS)
                           + .08*(f==0<env.refuels) + .08*(r==0<env.repairs))
    record = dict(**outcome(env,fam,seq),targets=targets,swapped=changed_targets,
                  altered_turns=changed_moves)
    return record,history,seq,rewards


def evaluate(cases,net,tag,swap=False,policy_factory=Policy):
    rows = []
    path = OUT/(tag+"-dev.jsonl")
    if path.exists():
        raise FileExistsError(path)
    for case in cases.values():
        row,*_ = episode(case,net,swap=swap,policy_factory=policy_factory)
        append(path,row)
        rows.append(row)
    stats = dict(success=sum(r["success"] for r in rows),
                 families={f:sum(r["success"] for r in rows if r["family"]==f)
                           for f in sorted({r["family"] for r in rows})},
                 statuses=dict(Counter(r["status"] for r in rows)),
                 swapped=sum(r["swapped"] for r in rows),altered_turns=sum(r["altered_turns"] for r in rows))
    save(OUT/(tag+"-score.json"),stats)
    print(tag,stats,flush=True)
    return stats["success"]


def g00():
    torch.manual_seed(21101)
    checked("route_src")
    net = PhysicalNet().eval()
    net.planner.load_state_dict(torch.load(checked("i02"),weights_only=True,map_location="cpu"))
    weights(net,"before.pt")
    evaluate(bank("dev"),net,"G00")
    raw = E20/"itinerary/runs/I02/rl-08.jsonl"
    def index(path):
        return {r["name"]:(r["status"],r["moves"]) for r in map(json.loads,path.read_text().splitlines())}
    old,new = index(raw),index(OUT/"G00-dev.jsonl")
    if old!=new:
        raise RuntimeError(f"I02 trajectories differ: {sum(old[k]!=new.get(k) for k in old)}")
    save(OUT/"G00-match.json",dict(n=len(old),matched=100,reference_sha256=sha(raw)))


def shard_paths():
    folder = E20/"vision/runs/J01t"
    paths = [folder/f"shard-{i:03}.json" for i in range(50)]
    if hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in paths)).hexdigest()!=J01T_SHA:
        raise ValueError("J01t trajectory hashes")
    return paths


def collect():
    cases = bank("train")
    seen = set()
    for shard,path in enumerate(shard_paths()):
        features,priors,labels,kinds,snapshot_ids = [],[],[],[],[]
        nshots = 0
        for row in json.loads(path.read_text(encoding="utf-8")):
            name = row["name"]
            if name in seen:
                raise ValueError("repeated T00 map")
            seen.add(name)
            fam,level = cases[name]
            env = Environment(level)
            table = None
            width = len(level.grid[0])
            cells = len(level.grid)*width
            for step,ch in enumerate(row["moves"]):
                if step%3==0 and step<240:
                    view = BlindView.observe(env.view)
                    x,p,sites,k = task_geometry(view)
                    if table is None:
                        table = np.full((len(sites),cells),9999,np.int16)
                        for i,s in enumerate(sites):
                            for (xx,yy),d,_ in wave(level.grid,[(int(s%width),int(s//width))]):
                                table[i,yy*width+xx]=d
                    xx,yy = view.position
                    pos = yy*width+xx
                    mask = p[0]>-999
                    dest = np.where(mask,pos+OFFSETS[:,1]*width+OFFSETS[:,0],pos)
                    y = mask & (table[:,dest]==table[:,pos,None]-1)
                    active = sites!=pos
                    if not y[active].any(1).all():
                        raise ValueError("empty train target")
                    features.append(x[active].astype(np.float16))
                    priors.append(p[active].astype(np.float32))
                    labels.append(y[active])
                    kinds.append(k[active].astype(np.uint8))
                    snapshot_ids.append(np.full(active.sum(),nshots,np.int32))
                    nshots+=1
                env.step(MOVES[int(ch)])
            if env.status.name != row["status"] or env.steps != row["steps"]:
                raise ValueError(f"J01t replay differs on {name}")
            append(OUT/"G01d-trips.jsonl",outcome(env,fam,row["moves"]))
        data_path=OUT/f"labels-{shard:03}.npz"
        np.savez_compressed(data_path,x=np.concatenate(features),p=np.concatenate(priors),
                            y=np.concatenate(labels),k=np.concatenate(kinds),sid=np.concatenate(snapshot_ids))
        append(OUT/"G01d-shards.jsonl",dict(shard=shard,sha256=sha(data_path),snapshots=nshots,
                   pairs=sum(len(v) for v in labels),holdout=shard%10==9))
        print("G01d",shard,nshots,flush=True)
    assert len(seen)==1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run",choices=["G00","G01d","G01s-r1","G02","G03"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    tag=args.run
    with (OUT/(tag+"-started.json")).open("x",encoding="utf-8") as f:
        json.dump(dict(start=time.time(),code={p.name:sha(p) for p in HERE.glob("*.py")},
                       torch=torch.__version__,numpy=np.__version__,python=sys.version,inputs=FILES_SHA()),f)
    try:
        if tag in {"G01s-r1","G02"}:
            gpu=torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,1024**3/gpu.total_memory))
            save(OUT/(tag+"-gpu.json"),dict(device=gpu.name,total=gpu.total_memory,limit=1024**3))
        if tag=="G00":
            g00()
        elif tag=="G01d":
            collect()
        elif tag=="G03":
            evaluate(bank("dev"),load("frozen.pt"),"G03",True)
        else:
            from fit import supervise, reinforce
            (supervise if tag=="G01s-r1" else reinforce)()
        save(OUT/(tag+"-complete.json"),dict(end=time.time()))
    except BaseException:
        save(OUT/(tag+"-failed.json"),dict(end=time.time(),error=traceback.format_exc()))
        raise


def FILES_SHA():
    return {**{k:v[1] for k,v in FILES.items()},"J01t":J01T_SHA}


if __name__=="__main__":
    main()
