"""Сопоставить результаты с собственной исходной сетью на 11+33 картах train фазы 204."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch

from protocol import HERE, SEED, read, digest, course
from service_cycletemp49 import ACTORS, OUT as GRID, TRIAL, ALG, G, SEEDS, COUNTS, FOLDER, prepare, source
from service_cycle_transfer179 import cycle, OUT as OLD
from service_post48 import rows_of
from service_radial47 import policy
from retry_candidates import rides

OUT = HERE / "cycletransfer204"


def setup():
    _, within, _, _ = prepare()
    hard = [p["task_id"] for p in within]
    orders = read(TRIAL/"orders.json")
    assert read(GRID/"registration.json")["orders"] == digest(TRIAL/"orders.json")
    assert read(GRID/"registration.json")["train"] == digest(FOLDER/"train.json")
    _, rows, ref, _ = rows_of(0)
    fresh, new = source("eachnativefull")
    assert rows == fresh
    rows = {r["task_id"]:r for r in rows}
    previous = {k:dict(zip(rows,t,strict=True)) for k,t in (("ref",ref),("new",new))}
    assert len(rows)==960 and all("train" in r["name"] for r in rows.values())
    lessons = {}
    cycles = {}
    for seed in SEEDS:
        plan = orders[str(seed)]["within"]
        preserve = [k for k,t in plan if t=="won"]
        assert Counter(k for k,t in plan if t=="miss")==Counter({k:3 for k in hard})
        tasks = hard + preserve
        assert len(set(tasks)) == len(tasks) == 44
        lessons[seed] = tasks
        for key in ("ref","new"):
            earlier = previous[key]
            assert all(earlier[k]["success"] for k in preserve)
            assert sum(earlier[k]["success"] for k in hard) == (0 if key=="ref" else 4)
            cycles[key] = {k:cycle(rows[k],earlier[k]) for k in hard}
        assert all(m["period"] for m in cycles["ref"].values())
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),tasks={str(k):v for k,v in lessons.items()},
        train=digest(FOLDER/"train.json"),grid=digest(GRID/"registration.json"),orders=digest(TRIAL/"orders.json"),
        controls=digest(TRIAL/"complete.json"),source={k:digest(f/"weights.pt") for k,f in ACTORS.items()},
        before=cycles,imports={p:digest(HERE/p) for p in ("service_cycletemp49.py","service_cycle_transfer179.py",
        "service_post48.py","service_post176.py","service_post49.py","service_radial47.py","retry_candidates.py")},
        design="Full CPU greedy train rides after 66 groups, 11 hard and 33 retention tasks. Pair with the respective original network. Prior 179 controls included once per seed and method."))
    return rows,previous,lessons,cycles,orders


def completed(root):
    data = read(root/"complete.json")
    assert data["registration"]==digest(root/"registration.json")
    return [p for p in data["outcomes"]+data["repeat"] if p["lesson"]=="within" and p["planned_groups"]==COUNTS[-1]]


def branch(point,root,rows,previous,lessons,cycles,orders):
    seed = point["seed"]
    method = point["method"]
    key = point.get("parent","ref")
    assert seed in SEEDS and method in ALG and point["group"]==G==4
    folder = HERE/"runs"/f'{method}-g4-{point["origin"]}-s{seed}-{root.name}'/str(point["commands"])
    meta = read(folder/"summary.json")
    cfg = meta["config"]
    assert cfg["group_plan"]==digest(root/"registration.json")
    assert cfg["source_weights"]==digest(ACTORS[key]/"weights.pt")
    assert meta["weights"]==point["weights"]==digest(folder/"weights.pt")
    assert meta["dev"]==point["dev"] and meta["groups"]==COUNTS[-1]==66
    groups = [json.loads(b) for b in (folder.parent/"groups.jsonl").read_bytes().splitlines()]
    assert len(groups)==66 and all(len(g["rides"])==G for g in groups)
    assert [[g["task"],g["kind"]] for g in groups]==orders[str(seed)]["within"]
    assert sum(t["steps"] for g in groups for t in g["rides"])==meta["commands"]==point["commands"]
    temp,lr = cfg["temperature"],cfg["learning_rate"]
    assert temp==point.get("temp",.1) and lr==point.get("lr",.000025)
    tag = f"{key}-{method}-t{round(temp*1000)}-a{round(lr*1000000)}-{seed}"
    path = OUT/(tag+".json")
    reg = digest(OUT/"registration.json")
    tasks = lessons[seed]
    if not path.exists():
        net = policy(folder/"weights.pt","cpu")
        entries = []
        for i in range(0,len(tasks),16):
            ids = tasks[i:i+16]
            records = rides(net,[rows[j] for j in ids],0.,SEED)
            entries += [dict(task=j,ride=t,**cycle(rows[j],t)) for j,t in zip(ids,records,strict=True)]
        course.register(path,dict(registration=reg,summary=digest(folder/"summary.json"),weights=meta["weights"],
            groups=digest(folder.parent/"groups.jsonl"),entries=entries))
    saved = read(path)
    assert saved["registration"]==reg and saved["summary"]==digest(folder/"summary.json")
    assert saved["weights"]==meta["weights"] and saved["groups"]==digest(folder.parent/"groups.jsonl")
    totals = Counter()
    retained = Counter()
    for task,entry in zip(tasks,saved["entries"],strict=True):
        t = entry["ride"]
        parent = previous[key][task]
        assert task==entry["task"] and parent["name"]==t["name"]==rows[task]["name"]
        assert len(t["commands"])==t["steps"] and t["success"]==(t["status"]=="SUCCESS")
        before = bool(cycles[key].get(task,{}).get("period",0))
        after = bool(entry["period"])
        won = bool(t["success"])
        stats = totals if task in cycles[key] else retained
        stats.update(dict(maps=1,won=int(won),lost=int(parent["success"] and not won),gained=int(won and not parent["success"]),
            cyclic_before=int(before),cyclic_after=int(after),escaped=int(before and not after),rescued=int(before and won),
            introduced=int(after and not before),steps=t["steps"],same=int(parent["commands"]==t["commands"])))
    assert totals["maps"]==11 and retained["maps"]==33 and totals["won"]-totals["gained"]+totals["lost"]==(4 if key=="new" else 0)
    if root==TRIAL:
        old = read(OLD/f"{method}-within-{seed}"/"result.json")
        assert old["weights"]==meta["weights"]
        for name,c in (("within",totals),("preserved",retained)):
            assert all(old["stats"][name][k]==c[k] for k in ("won","same","steps","maps"))
    print(tag,totals["won"],totals["gained"],totals["lost"],retained["won"],meta["dev"],flush=True)
    return tag,dict(receipt=digest(path),actor=key,temperature=temp,lr=lr,seed=seed,method=method,
        dev=meta["dev"],hard=totals,retained=retained)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    args = setup()
    results = {}
    controls = completed(TRIAL)
    assert len(controls)==4
    for root,points in ((TRIAL,controls),(GRID,completed(GRID) if not sys.argv[1:] else [])):
        for pt in points:
            if (HERE/"verified-target.json").exists():return
            tag,record = branch(pt,root,*args)
            assert tag not in results
            results[tag] = record
    if sys.argv[1:]:
        assert sys.argv[1:]==["--controls"]
        return
    assert len(results)==32
    assert {(p["actor"],p["temperature"],p["lr"],p["method"],p["seed"]) for p in results.values()}=={
        (k,t,l,m,s) for k in ACTORS for t in (.05,.1) for l in (.000025,.0001) for m in ALG for s in SEEDS}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
        complete=digest(GRID/"complete.json"),results=results))


if __name__=="__main__":
    main()
