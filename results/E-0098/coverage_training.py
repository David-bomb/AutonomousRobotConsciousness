"""Парное продолжение одной SARSA с исходными и сбалансированными стартами."""
import random
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from probe import counts, trips
from study import (CONFIG, E96, E97, HERE, RESULTS, StudyRide, digest, event,
                   learning, lines, read, save, trainer)

ROOT=HERE/"coverage-training"


def locate(grid, symbol):
    return next((row.index(symbol),y) for y,row in enumerate(grid) if symbol in row)


def zone(x,y,w,h):
    edges=int(x in (0,w-1))+int(y in (0,h-1))
    return ("inside","edge","corner")[edges]


def options(row, location):
    grid=row["grid"]
    w,h=len(grid[0]),len(grid)
    ax,ay=locate(grid,"A")
    bx,by=locate(grid,"B")
    dx,dy=bx-ax,by-ay
    available=[]
    for y in range(h):
        for x in range(w):
            if zone(x,y,w,h)!=location or not (0<=x+dx<w and 0<=y+dy<h):
                continue
            if grid[y][x] not in "FR" and grid[y+dy][x+dx] not in "FR":
                available.append((x,y))
    return available


def balanced(source):
    rng=random.Random(98101)
    assigned={}
    for direction in range(8):
        group=[r for r in source if r["group"]==direction]
        zones=["corner"]*4+["edge"]*3+["inside"]*3
        assert len(zones)==len(group)
        candidates={(r["name"],z):options(r,z) for r in group for z in set(zones)}
        for attempt in range(1000):
            rng.shuffle(zones)
            if all(candidates[r["name"],z] for r,z in zip(group,zones)):
                break
        else:
            raise RuntimeError("Cannot balance retained station positions")
        for r,z in zip(group,zones):
            grid=[list(line) for line in r["grid"]]
            a,b=(locate(r["grid"],symbol) for symbol in "AB")
            possible=candidates[r["name"],z]
            x,y=a if a in possible else rng.choice(possible)
            grid[a[1]][a[0]]=grid[b[1]][b[0]]="."
            grid[y][x]="A"
            grid[y+b[1]-a[1]][x+b[0]-a[0]]="B"
            assigned[r["name"]]=dict(r,grid=["".join(line) for line in grid],location=z,
                paired_with=r["name"],name=r["name"].replace("c96-train-p2","c96-train-e98-balanced"))
    output=[assigned[r["name"]] for r in source]
    assert Counter(r["location"] for r in output)==dict(corner=32, edge=24, inside=24)
    return output


def banks():
    train=lines(E96/"train.jsonl")
    source=[r for r in train if r["tier"]==2]
    return source,balanced(source),[r for r in train if r["tier"]==1][:16]


def evalsets():
    stage=lines(E96/"stage.jsonl")
    result={f"p{i}":[r for r in stage if r["tier"]==i] for i in (1,2,3)}
    result["transfer"]=[r for r in lines(RESULTS/"E-0095/data/stage.jsonl") if r["stage"]==1]
    result["novel"]=read(HERE/"diagnostic-fields.json")
    return result


def prepare():
    ROOT.mkdir(exist_ok=True)
    original,changed,_=banks()
    validation={tuple(r["grid"]) for rows in evalsets().values() for r in rows}
    for a,b in zip(original,changed):
        assert tuple(a["grid"]) not in validation and tuple(b["grid"]) not in validation
        for sym in "FR":
            assert locate(a["grid"],sym)==locate(b["grid"],sym)
        for j in (0,1):
            assert (locate(a["grid"],"A")[j]-locate(a["grid"],"B")[j]
                    ==locate(b["grid"],"A")[j]-locate(b["grid"],"B")[j])
    save(ROOT/"balanced.json",changed)
    fields={k:[r["name"] for r in v] for k,v in evalsets().items()}
    plan=dict(start=digest(E97/"log-v1/p2-n80/state.pt.gz"),code=digest(Path(__file__)),
        bank=digest(ROOT/"balanced.json"),budget=trainer.BUDGET,primary=["p2","novel"],
        secondary=["p1","p3","transfer"],evaluation=fields,modes=["greedy"],variants=["original","balanced"],
        seed=98101,review=16,estimated_conditions="common optimizer, weights, exploration state and map sampler",
        weight_selection="one checkpoint at end of budget per arm")
    if (ROOT/"plan.json").exists():
        assert plan==read(ROOT/"plan.json")
    save(ROOT/"plan.json",plan)


def run():
    prepare()
    event("C98-COVERAGE-PLAN","Парное дообучение из одного снимка. Один блок с исходными или сбалансированными стартами, обычный выбор из восьми команд.",ROOT/"plan.json")
    original,changed,review=banks()
    result={}
    for name,current in (("original",original),("balanced",changed)):
        base=ROOT/name
        learner=learning.Learner(CONFIG.copy())
        assert next(learner.net.parameters()).is_cuda
        trainer.restore(E97/"log-v1/p2-n80/state.pt.gz",learner)
        with patch.multiple(trainer,OpenRide=StudyRide,event=event):
            trainer.train(learner,current,review,2,3,base,"log-v1",f"C98-COVERAGE-{name}")
        learner.net.eval()
        scores={}
        for key,rows in evalsets().items():
            samples=trips(learner.net,rows,"log-v1","greedy")
            save(base/f"{key}-rides.json",samples)
            scores[key]=counts(samples)
        result[name]=scores
        save(base/"frozen.json",scores)
        event("C98-COVERAGE-"+name+"-V","Жадная диагностика замороженного снимка, 160 карт.",base/"frozen.json")
        print(name,[(k,v["finishes"]) for k,v in scores.items()],flush=True)
    save(ROOT/"result.json",result)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Pass prepare or run")
