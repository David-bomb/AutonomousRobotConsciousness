"""Paired physical trials on the newly generated wave eleven maps and an immutable promotion."""
import argparse
from copy import copy
import json
import os
import sys

from prepare_wave3 import DIP, HERE, ROOT, digest, encode, put

MODES=("first","probe","first-then-probe")


def dependencies():
    parent=DIP/"wave9/seal.json"
    probe=DIP/"transfer/topology/selected/seal.json"
    assert digest(parent)=="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca"
    assert digest(probe)=="d275cf0f34b3bbaffe6164d02e0a0d5ba326d469e91c5c59785f9eca6cab94e1"
    files={p:h for src in (parent,probe) for n,h in json.loads(src.read_bytes())["files"].items()
           for p in [(src.parent/n).resolve()]}
    for p,h in files.items(): assert digest(p)==h,p
    return files


def freeze():
    files=dependencies()
    material={str(p.relative_to(ROOT).as_posix()):h for p,h in files.items()}
    spec=dict(files=material,entry=digest(HERE/"probe_entry.py"),plan=digest(HERE/"wave11-plan.json"))
    put(HERE/"wave11-candidates.json",encode(spec))
    return spec


def trial(label,ctrl=None,modes_to_run=MODES,banks="development-eleven",output="probe-central",registration="wave11-candidates.json"):
    from probe_entry import policy
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT))
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    if ctrl is None:ctrl=policy(ROOT)
    moves=tuple(Move)
    source=ROOT/"results/E-0016/data/dev.jsonl" if label=="dev" else HERE/banks/f"block-{label}.jsonl"
    if label!="dev":
        assert digest(source)==json.loads((source.parent/"manifest.json").read_bytes())["banks"][source.name]["sha256"]
    rows=list(map(json.loads,source.read_bytes().splitlines()))
    out=HERE/output/label
    out.mkdir(parents=True,exist_ok=True)
    stamp=digest(HERE/registration)
    for row in rows:
        path=out/(row["name"]+".json")
        if path.exists():
            assert json.loads(path.read_bytes())["registration"]==stamp
            continue
        level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        stack=[(Environment(level,health_period=2),(None,None),bytearray(),modes_to_run)]
        batch={}
        while stack:
            env,pair,actions,modes=stack.pop()
            while env.status==Status.RUNNING:
                v=env.view
                groups={}
                for mode in modes:
                    a=int(ctrl.scores(v,pair,mode).argmax())
                    groups.setdefault(a,[]).append(mode)
                pair=v.fuel_distance,v.repair_distance
                branches=list(groups.items())
                for a,group in branches[1:]:
                    side=copy(env)
                    side._memory=copy(env._memory)
                    side.step(moves[a])
                    stack.append((side,pair,actions+bytes([a]),group))
                a,modes=branches[0]
                env.step(moves[a])
                actions.append(a)
            for mode in modes:
                batch[mode]=dict(outcome=env.status.name,steps=env.steps,actions=actions.hex(),
                                 refuels=env.refuels,repairs=env.repairs)
        assert set(batch)==set(modes_to_run)
        put(path,encode(dict(registration=stamp,geometry=row["geometry"],runs=batch)))
    print("Completed",label,flush=True)


def decide():
    scores={}
    for label in ("dev","1","2","3","4"):
        rows=[json.loads(p.read_bytes()) for p in (HERE/"probe-central"/label).glob("*.json")]
        assert len(rows)==len({r["geometry"] for r in rows})==100
        scores[label]={}
        for mode in MODES:
            paired=[(r["runs"]["first"]["outcome"]=="SUCCESS",r["runs"][mode]["outcome"]=="SUCCESS") for r in rows]
            scores[label][mode]=dict(wins=sum(b for a,b in paired),rescued=sum(b and not a for a,b in paired),
                                     lost=sum(a and not b for a,b in paired))
    candidates=[]
    for order,mode in enumerate(MODES[1:]):
        fresh=[scores[k][mode] for k in ("1","2","3","4")]
        gains=[x["rescued"]-x["lost"] for x in fresh]
        dev=scores["dev"][mode]["wins"]
        if dev>=87 and min(gains)>=-4 and sum(gains)>=4:
            candidates.append((min(x["wins"] for x in fresh),sum(x["wins"] for x in fresh),dev,-order,mode))
    winner=max(candidates)[-1] if candidates else None
    decision=dict(scores=scores,promoted=winner,registration=digest(HERE/"wave11-candidates.json"))
    put(HERE/"wave11-decision.json",encode(decision))
    print(decision,flush=True)
    if winner is None:return
    folder=HERE/"wave11"
    folder.mkdir(exist_ok=True)
    put(folder/"probe_entry.py",(HERE/"probe_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(family=winner,decision=digest(HERE/"wave11-decision.json"))))
    files={os.path.relpath(p,DIP/"wave11").replace("\\","/"):h for p,h in dependencies().items()}
    files.update({n:digest(folder/n) for n in ("probe_entry.py","selection.json")})
    extra=json.loads((DIP/"wave9/seal.json").read_bytes())["extra_train"]
    for k,v in json.loads((HERE/"development-eleven/manifest.json").read_bytes())["banks"].items():
        extra["../development-eleven/"+k]=v["sha256"]
    put(folder/"seal.json",encode(dict(entry="probe_entry",pythonpath=["."],weights="selection.json",files=files,extra_train=extra)))
    print(digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",help="freeze, decide or comma-separated bank labels")
    args=parser.parse_args()
    freeze()
    if args.action=="decide":decide()
    elif args.action!="freeze":
        for block in args.action.split(","):trial(block)
