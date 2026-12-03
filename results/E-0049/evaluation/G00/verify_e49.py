"""Verify the frozen expert choice against E49 and that expert's full archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path("C:/Users/David/University/Diplom")
EXP=ROOT/"results/E-0049"
SRC=EXP/"runs"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
sys.path[:0]=[str(EXP),str(ROOT/"results/E-0018"),str(ROOT)]
import numpy as np
import torch
import torch.nn.functional as F
from landmarks import static_features
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from portfolio import machines, load_policy


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def indexed(path):
    data=list(map(json.loads,path.read_bytes().splitlines()))
    assert len(data)==len({r["name"] for r in data})==100
    return {r["name"]:r for r in data}


def write(path,obj):
    with path.open("x",encoding="utf-8") as file:
        json.dump(obj,file,ensure_ascii=False,indent=2)


def raw_choice(view, weights):
    if weights is None:
        return 0
    x=torch.from_numpy(static_features(view))
    for i in (0,2,4):
        x=F.linear(x,weights[f"net.{i}.weight"],weights[f"net.{i}.bias"])
        if i!=4:
            x=F.silu(x)
    return int(x.argmax())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("G00","G03"))
    phase=parser.parse_args().phase
    torch.set_num_threads(1)
    assert digest(DEV)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    dev=indexed(DEV)
    registry=read(SRC/"G-LOCK/registry.json")
    experts=[];sources={}
    for key in ("G05","L02","Q05","P04D"):
        p=ROOT/"results"/registry[key]["file"]
        assert digest(p)==registry[key]["sha"]
        experts.append(indexed(p));sources[key]=digest(p)
    warm=SRC/"G-SCREEN/frozen.pt"
    assert digest(warm)=="82db5266d1ffe76bdfeb9579a3430e2a356e1079b09e7beac827c99199833854"
    out=EXP/"evaluation"/phase
    out.mkdir(parents=True,exist_ok=True)
    if phase=="G00":
        arms=[("off",None,SRC/"G00/off.jsonl"),("supervised",warm,SRC/"G00/supervised.jsonl")]
    else:
        candidates=[]
        for u in (16,32,64):
            scores=indexed(SRC/"G02"/f"rl-{u:02}.jsonl")
            wins=[r for r in scores.values() if r["status"]=="SUCCESS"]
            candidates.append((-len(wins),sum(r["steps"] for r in wins),u))
        update=min(candidates)[2]
        frozen=SRC/"G02/frozen.pt"
        assert digest(frozen)==digest(SRC/"G01t"/f"rl-{update:02}.pt")==read(SRC/"G02/selection.json")["sha"]
        arms=[(f"rl-{update:02}",frozen,SRC/"G02"/f"rl-{update:02}.jsonl")]
    report={}
    for tag,path,reference in arms:
        weights=None if path is None else torch.load(path,weights_only=True,map_location="cpu")
        author=indexed(reference)
        assert author.keys()==dev.keys()
        errors=[];reasons=Counter();chosen=Counter();comparisons=0
        with (out/(tag+"-dev.jsonl")).open("x",encoding="utf-8") as file,torch.inference_mode():
            for name,r in dev.items():
                e=Environment(Level.parse("\n".join([name,f"{r['fuel']} {r['health']}",*r["grid"]])))
                initial=BlindView.observe(e.view)
                index=raw_choice(initial,weights)
                factory,net=machines()[index]
                actor=factory(net) if phase=="G00" else load_policy(path)
                fixed_features=static_features(initial)
                moves=[]
                while e.status is Status.RUNNING:
                    v=BlindView.observe(e.view)
                    assert np.array_equal(fixed_features,static_features(v)),name
                    if phase=="G03":
                        assert actor.choice(v)==index,name
                    cmd=actor(v);moves.append(str(MOVES.index(cmd)));e.step(cmd)
                row=dict(name=name,family=r["family"],expert=index,choices=str(index)*e.steps,
                         moves="".join(moves),steps=e.steps,status=e.status.name,
                         success=int(e.status is Status.SUCCESS),refuels=e.refuels,repairs=e.repairs)
                archive=experts[index][name]
                for source,gold,fields in (("G00/G02",author[name],tuple(row)),
                        ("single",archive,("moves","steps","status","refuels","repairs"))):
                    diff=[k for k in fields if k in gold and row[k]!=gold[k]]
                    if diff:
                        errors.append(dict(name=name,source=source,fields=diff))
                file.write(json.dumps(row)+"\n");file.flush()
                comparisons+=e.steps;chosen[index]+=1;reasons[e.status.name]+=1
        report[tag]=dict(n=100,score=reasons["SUCCESS"],steps= comparisons,choices=chosen,reasons=reasons,mismatches=errors,
                         weights=digest(path) if path else None,reference=digest(reference),rows=digest(out/(tag+"-dev.jsonl")))
    write(out/"verification.json",dict(phase=phase,dev=digest(DEV),sources=sources,driver=digest(Path(__file__)),arms=report))
    print(phase,[(k,r["score"],len(r["mismatches"])) for k,r in report.items()],flush=True)
    return int(any(r["mismatches"] for r in report.values()))


if __name__=="__main__":
    raise SystemExit(main())
