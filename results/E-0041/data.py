"""Y01D. Native training trajectories and snapshot-only features in separate records."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network, site_features
import torch
import numpy as np


TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
BASE = ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
PINS = {TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"}
RUNS = HERE/"runs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path, value):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,ensure_ascii=False)+"\n")


def records(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def bank(path):
    if path not in (TRAIN,DEV) or sha(path)!=PINS[path]:
        raise ValueError("unapproved bank")
    return records(path)


def environment(row):
    level = Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    return Environment(level)


def initial():
    if sha(BASE)!=PINS[BASE]:
        raise ValueError("G05 hash mismatch")
    net = Network().eval()
    net.guard.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return net


def init_worker():
    global network
    torch.set_num_threads(1)
    network = initial()


def sample_case(job):
    index,row,label,held,with_witness,with_g05 = job
    env = environment(row)
    enc = Encoder(network)
    w = len(row["grid"][0])
    start = env.level.start[1]*w+env.level.start[0]
    samples, traces = [], []
    def snapshot(v,visited,source,t):
        x,kinds,mask,sites,estimated,_,_ = site_features(v)
        alternate = site_features(v,True)[0] if t and estimated!=v.position[1]*w+v.position[0] else x
        _,_,_,base_target = enc.guard.inputs(v)
        goal = int(sites[0])
        target = next((y*w+x for kind,(x,y) in zip(label["kinds"],label["sites"]) if kind not in visited),goal)
        slot = int(np.flatnonzero(sites==target)[0])
        if not mask[slot]:
            raise ValueError((row["name"],target,visited))
        samples.append(dict(x=x,alternative=alternate,kinds=kinds,valid=mask,label=slot,
                            baseline=int(np.flatnonzero(sites==base_target)[0]),estimated_start=int(estimated==start),
                            case=index,held=int(held),source=source,step=t,services=len(visited)))
    snapshot(BlindView.observe(env.view),set(),0,0)
    for mode,enabled in (("witness",with_witness),("g05",with_g05)):
        if not enabled:
            continue
        env.reset()
        visited = set()
        history, moves = [], []
        track = label["path"]
        while env.status is Status.RUNNING:
            v = BlindView.observe(env.view)
            if 0 < env.steps <= 150:
                history.append((v,visited.copy(),env.steps))
            if mode=="witness":
                a,b = track[env.steps:env.steps+2]
                dx,dy = b[0]-a[0],b[1]-a[1]
                action = next(i for i,move in enumerate(MOVES) if move.value==(dx,dy))
            else:
                x,prior,_,_ = enc.guard.inputs(v)
                with torch.no_grad():
                    action = int(network.guard(torch.from_numpy(x),torch.from_numpy(prior)).argmax())
            env.step(MOVES[action])
            moves.append(str(action))
            xx,yy=env.position
            symbol=env.level.grid[yy][xx]
            if symbol in "FR":
                visited.add(symbol)
        if mode=="witness" and (env.status is not Status.SUCCESS or env.steps!=len(track)-1):
            raise ValueError("wrong native witness")
        for i in np.linspace(0,len(history)-1,min(6,len(history)),dtype=int):
            v,visited,t=history[i]
            snapshot(v,visited,1 if mode=="witness" else 2,t)
        traces.append(dict(name=row["name"],mode=mode,steps=env.steps,status=env.status.name,moves="".join(moves)))
    return samples,traces


def save_shard(out, index, entries):
    max_sites=max(len(r["x"]) for r in entries)
    fields={}
    for key in ("x","alternative","kinds","valid"):
        first=entries[0][key]
        arr=np.zeros((len(entries),max_sites,*first.shape[1:]),dtype=first.dtype)
        for i,r in enumerate(entries):
            arr[i,:len(r[key])]=r[key]
        fields[key]=arr
    for key in ("label","baseline","estimated_start","case","held","source","step","services"):
        fields[key]=np.asarray([r[key] for r in entries])
    np.savez_compressed(out/f"shard-{index:03}.npz",**fields)


def main():
    source=RUNS/"Y01L"
    ready=json.loads((source/"ready.json").read_text(encoding="utf-8"))
    if sha(source/"labels.jsonl")!=ready["labels"] or sha(source/"split.json")!=ready["split"]:
        raise ValueError("training labels changed")
    data=bank(TRAIN)
    labels={r["name"]:r for r in records(source/"labels.jsonl")}
    split={k:set(v) for k,v in json.loads((source/"split.json").read_text(encoding="utf-8")).items()}
    out=RUNS/"Y01D"
    out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(train=PINS[TRAIN],base=PINS[BASE],labels=ready["labels"],split=ready["split"],
                                 source=sha(Path(__file__)),actor=sha(HERE/"policy_impl.py")))
    jobs=[(i,r,labels[r["name"]],r["name"] in split["held"],
           r["name"] in split["trace_fit"] or r["name"] in split["trace_held"],
           r["name"] in split["g05_fit"] or r["name"] in split["g05_held"]) for i,r in enumerate(data)]
    entries=[];shard=0;total=0
    with ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool:
        for i,(items,traces) in enumerate(pool.map(sample_case,jobs,chunksize=4)):
            entries.extend(items);total+=len(items)
            for trace in traces:
                append(out/"traces.jsonl",trace)
            if (i+1)%100==0 or i+1==len(jobs):
                save_shard(out,shard,entries)
                shard+=1;entries=[]
    write(out/"ready.json",dict(cases=len(jobs),rows=total,shards=shard,traces=sha(out/"traces.jsonl"),
                                sha256={p.name:sha(p) for p in out.glob("*.npz")}))


if __name__=="__main__":
    main()
