"""Paired physical rollouts on four fixed hundreds with an independent action-ledger replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from inspect import signature
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT), str(RESULTS / "diplom-rl80"), str(RESULTS / "verification-rl80")]
for setting in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from maze.datasets import geometry
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level
from suite import SOURCES, object_hash

MOVES = tuple(Move)
BANKS = dict(zip(("dev","I","II","III"), ("results/E-0016/data/dev.jsonl", *SOURCES), strict=True))
MODELS = {
    "conservative": ("results.E-0016.prev-two.cautious_policy","verification-rl80/wave3-conservative/model.pt",
                     "f9bd509a7d4778f4d0e33cd1ad3924f8eb8a0923086c8448b42ac7ebddee35bf"),
    "protected": ("protected_policy","diplom-rl80/protected-search/learned/model.pt",
                  "8f651f28b813ee16cf6f27759a692aa3c12af351ab3ec0d22f3f0e1fb4595c3f"),
}

def digest(data):
    return sha256(data).hexdigest()

def persist(path, value):
    if path.exists():
        assert json.loads(path.read_bytes()) == value, path
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(path)

def banks():
    records=[]
    old=json.loads((RESULTS/"E-0013/manifest.json").read_bytes())["sets_sha256_lf"]
    dev=json.loads((RESULTS/"E-0016/data/manifest.json").read_bytes())["splits"]["dev"]["sha256"]
    for split, src in BANKS.items():
        raw=(ROOT/src).read_bytes()
        if split=="dev":
            assert digest(raw.replace(b"\r\n",b"\n"))==dev
        else:
            assert digest(raw.replace(b"\r\n",b"\n"))==old[split]
        rows=[json.loads(line) for line in raw.splitlines()]
        assert len(rows)==100 and Counter(r["tier"] for r in rows)=={f"H{k}":25 for k in range(1,5)}
        for r in rows:
            assert r["geometry"]==geometry(tuple(r["grid"]))
            records.append(dict(split=split,id=r["name"],grid=r["grid"],fuel=r["fuel"],health=r["health"],
                                tier=r["tier"],geometry=r["geometry"],scenario=object_hash([r["grid"],r["fuel"],r["health"]])))
    assert len({r["geometry"] for r in records})==400
    return records

def make_level(row):
    return Level.parse("\n".join([row["id"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))

def replay(row, result, period):
    """Reconstruct from map and action sequence, without using the environment's movement or service code."""
    grid=row["grid"]
    w,h=len(grid[0]),len(grid)
    start,goal=([ (x,y) for y,line in enumerate(grid) for x,c in enumerate(line) if c==sym ][0] for sym in "AB")
    x,y=start
    fuel,health=row["fuel"],row["health"]
    refuels=repairs=0
    outcome="RUNNING"
    actions=bytes(map(int,result["actions"]))
    assert actions and digest(actions)==result["actions_sha256"]
    def road(a,b):
        return 0<=a<w and 0<=b<h and grid[b][a] not in "#?"
    for step,act in enumerate(actions,1):
        assert outcome=="RUNNING" and act<8
        dx,dy=MOVES[act].value
        fuel-=1
        if step%period==0:
            health-=1
        if road(x+dx,y+dy) and (not dx or not dy or (road(x+dx,y) and road(x,y+dy))):
            x,y=x+dx,y+dy
            if grid[y][x]=="F":
                fuel=100
                refuels+=1
            if grid[y][x]=="R":
                health=100
                repairs+=1
        if (x,y)==goal: outcome="SUCCESS"
        elif fuel==0: outcome="EMPTY"
        elif health==0: outcome="BROKEN"
        elif step>=8*w*h: outcome="LIMIT"
    assert outcome!="RUNNING"
    assert (outcome,step,refuels,repairs,[x,y],[fuel,health])==tuple(
        result[k] for k in ("outcome","steps","refuels","repairs","final_position","final")),row["id"]

def init(arms):
    import torch
    torch.set_num_threads(1)
    global LOADERS
    LOADERS={}
    for arm,(module,file,weight_hash) in arms.items():
        blob=Path(file).read_bytes()
        assert digest(blob)==weight_hash
        sys.path.insert(0,str(Path(file).parent))
        load=import_module(module).load
        LOADERS[arm]=(load,blob)

def drive(job):
    row,arm,period,condition,weight_hash=job
    load,data=LOADERS[arm]
    net=load(data)
    if hasattr(net,"reset"):
        net.reset()
    assert net.previous==(None,None)
    env=Environment(make_level(row),health_period=period)
    cache={}
    cacheable="cache" in signature(net.choose).parameters
    actions=bytearray()
    while env.status is Status.RUNNING:
        view=env.view
        move=net.choose(view,cache) if cacheable else net.choose(view)
        assert net.previous==(view.fuel_distance,view.repair_distance)
        actions.append(MOVES.index(move))
        env.step(move)
    result=dict(outcome=env.status.name,steps=env.steps,refuels=env.refuels,repairs=env.repairs,
                final_position=list(env.position),final=[env.fuel,env.health],actions="".join(map(str,actions)),
                actions_sha256=digest(actions))
    save_result(row,result,condition,period,weight_hash,"physical")
    return row["id"]

def path_for(row,condition):
    return HERE/condition/row["split"]/(row["id"]+".json")

def save_result(row,result,condition,period,weight_hash,source):
    replay(row,result,period)
    item={k:row[k] for k in ("id","split","geometry","scenario","tier")}
    item.update(period=period,weights=weight_hash,source=source,**result)
    persist(path_for(row,condition),item)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm",choices=["all",*MODELS],default="all")
    ap.add_argument("--new",action="store_true")
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--sha256",help="Required for each freshly trained model")
    ap.add_argument("--module",help="Loader module for a freshly trained deployment")
    ap.add_argument("--weights",type=Path,help="Override freshly trained deployment path")
    args=ap.parse_args()
    rows=banks()
    arms={}
    for arm,(module,original,weight_hash) in MODELS.items():
        if args.arm not in ("all",arm): continue
        path=RESULTS/original
        if args.new:
            assert args.arm!="all" and args.sha256
            path=args.weights or HERE.parent/arm/"model.pt"
            module=args.module or module
            weight_hash=args.sha256
        assert digest(path.read_bytes())==weight_hash
        arms[arm]=(module,str(path.resolve()),weight_hash)
    historic_path=RESULTS/"verification-rl80/wave3-conservative/independent/episodes.jsonl"
    historic={r["geometry"]:r for r in map(json.loads,historic_path.read_bytes().splitlines())}
    plans=[]
    jobs=[]
    for arm,(module,file,weight_hash) in arms.items():
        for period in ([2] if args.new else [2,1]):
            cond=f"{arm}-{'retrained' if args.new else 'original'}-p{period}"
            plans.append((cond,arm,period,weight_hash))
            for split in BANKS:
                (HERE/cond/split).mkdir(exist_ok=True,parents=True)
            lock=dict(arm=arm,module=module,weights=weight_hash,period=period,trained=args.new,
                      banks={k:digest((ROOT/f).read_bytes().replace(b"\r\n",b"\n")) for k,f in BANKS.items()},
                      env_sha256=digest((ROOT/"maze/environment.py").read_bytes().replace(b"\r\n",b"\n")),
                      physics="global physical actions since reset; subtract health at positive multiples of period; service after debit",
                      outcome="SUCCESS only; full episode; original supplies and original per-map step limit")
            persist(HERE/cond/"lock.json",lock)
            for r in rows:
                p=path_for(r,cond)
                if p.exists():
                    item=json.loads(p.read_bytes())
                    assert item["geometry"]==r["geometry"] and item["scenario"]==r["scenario"] and item["weights"]==weight_hash and item["period"]==period
                    replay(r,item,period)
                elif arm=="conservative" and not args.new and period==1 and r["split"]!="dev":
                    x=historic[r["geometry"]]
                    assert x["split"]==r["split"] and x["id"]==r["id"] and x["scenario_sha256"]==r["scenario"]
                    assert x["checkpoint_sha256"]==weight_hash and x["initial"]==[r["fuel"],r["health"]]
                    assert x["initial_registers"]==[None,None] and x["policy_calls"]==x["steps"]
                    keys=("outcome","steps","refuels","repairs","final_position","final","actions","actions_sha256")
                    save_result(r,{k:x[k] for k in keys},cond,period,weight_hash,"independent/wave3-conservative")
                else:
                    jobs.append((r,arm,period,cond,weight_hash))
    # Interleave banks; run zero-shot period 2 first.
    tier_order={name:i for i,name in enumerate(BANKS)}
    jobs.sort(key=lambda j: (-j[2],int(j[0]["tier"][1:]),j[0]["id"][-2:],tier_order[j[0]["split"]],j[1]))
    if jobs:
        print(f"Physical rollouts pending: {len(jobs)}, workers {args.workers}",flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(arms,)) as pool:
            for n,_ in enumerate(pool.map(drive,jobs),1):
                if n%20==0:print(f"{n}/{len(jobs)}",flush=True)
    for cond,arm,period,weight_hash in plans:
        entries=[json.loads(path_for(r,cond).read_bytes()) for r in rows]
        for r,item in zip(rows,entries,strict=True): replay(r,item,period)
        summary={}
        for split in BANKS:
            batch=[item for item in entries if item["split"]==split]
            outcomes=Counter(item["outcome"] for item in batch)
            summary[split]=dict(total=len(batch),wins=outcomes["SUCCESS"],outcomes=dict(outcomes),
                                steps=sum(i["steps"] for i in batch),repairs=sum(i["repairs"] for i in batch))
        persist(HERE/cond/"summary.json",dict(weights=weight_hash,period=period,checked=len(entries),banks=summary,
                episodes_sha256=object_hash(entries)))
        print(cond,{k:v["wins"] for k,v in summary.items()},flush=True)

if __name__=="__main__":
    main()
