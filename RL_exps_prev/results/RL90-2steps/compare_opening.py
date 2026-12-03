"""Register and test the two possible precedences of frozen fuel-first and opening heads."""
import argparse
import json
import os
from prepare_wave3 import HERE,ROOT,DIP,digest,encode,put
from compare_probe import trial

PLAN=HERE/"wave13-plan.json"
MODES=("first","opening","first-then-opening","opening-then-first")


def frozen():
    spec=json.loads(PLAN.read_bytes())
    files={}
    for family,n in (("first",9),("opening",6)):
        p=DIP/f"wave{n}"/"seal.json"
        assert digest(p)==spec["inputs"][family]
        for name,h in json.loads(p.read_bytes())["files"].items():
            full=(p.parent/name).resolve()
            assert digest(full)==h and files.get(full,h)==h,full
            files[full]=h
    out=dict(files={p.relative_to(ROOT).as_posix():h for p,h in files.items()},
             plan=digest(PLAN),entry=digest(HERE/"opening_stack_entry.py"))
    put(HERE/"wave13-candidates.json",encode(out))
    return files


def read(label):
    rows=[json.loads(p.read_bytes()) for p in sorted((HERE/"opening-central"/label).glob("*.json"))]
    assert len(rows)==len({r["geometry"] for r in rows})==100
    assert all(r["registration"]==digest(HERE/"wave13-candidates.json") for r in rows)
    return rows


def decide():
    scores={}
    for label in ("dev","1","2","3","4"):
        rows=read(label)
        scores[label]={m:sum(r["runs"][m]["outcome"]=="SUCCESS" for r in rows) for m in MODES}
        if label=="dev":
            for mode,p in (("first",HERE/"first-central/first/dev.jsonl"),("opening",HERE/"wave6/development-actions.jsonl")):
                previous={r["geometry"]:r["actions"] for r in map(json.loads,p.read_bytes().splitlines())}
                assert all(previous[r["geometry"]]==r["runs"][mode]["actions"] for r in rows),mode
    blocks=("1","2","3","4")
    best_total=max(sum(scores[k][mode] for k in blocks) for mode in MODES[:2])
    choices=[]
    for j,name in enumerate(MODES[2:]):
        a=[scores[k][name] for k in blocks]
        floor=min(scores[k][name]-max(scores[k][s] for s in MODES[:2]) for k in blocks)
        if scores["dev"][name]>=87 and sum(a)>=best_total+4 and floor>=-4:
            choices.append((min(a),sum(a),scores["dev"][name],-j,name))
    winner=max(choices)[-1] if choices else None
    decision=dict(scores=scores,promoted=winner,development_actions_verified=200,
                  registration=digest(HERE/"wave13-candidates.json"))
    put(HERE/"wave13-decision.json",encode(decision))
    print(decision,flush=True)
    if not winner:return
    folder=HERE/"wave13";folder.mkdir(exist_ok=True)
    put(folder/"opening_stack_entry.py",(HERE/"opening_stack_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(family=winner,decision=digest(HERE/"wave13-decision.json"))))
    files={os.path.relpath(p,DIP/"wave13").replace("\\","/"):h for p,h in frozen().items()}
    files.update({n:digest(folder/n) for n in ("opening_stack_entry.py","selection.json")})
    extras={}
    for n in (6,9):extras.update(json.loads((DIP/f"wave{n}/seal.json").read_bytes())["extra_train"])
    for k,v in json.loads((HERE/"development-thirteen/manifest.json").read_bytes())["banks"].items():
        extras["../development-thirteen/"+k]=v["sha256"]
    put(folder/"seal.json",encode(dict(entry="opening_stack_entry",weights="selection.json",pythonpath=["."],files=files,extra_train=extras)))
    print(digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action")
    a=p.parse_args().action;frozen()
    if a=="decide":decide()
    elif a!="freeze":
        from opening_stack_entry import shared
        actor=shared(ROOT)
        for label in a.split(","):trial(label,actor,MODES,"development-thirteen","opening-central","wave13-candidates.json")
