"""Evaluate the fixed inverse-history controller on five registered development blocks."""
import argparse
import importlib.util
import json
import os
import sys
from prepare_wave3 import HERE, DIP, ROOT, digest, encode, put
from compare_probe import trial

PLAN=HERE/"wave14-plan.json"
FRESH=HERE/"development-fourteen"
WORKER=HERE.parent/"diplom-rl90-origin/inverse-history"
MODES=("first","rank-mid")


def register():
    plan=json.loads(PLAN.read_bytes())
    freeze=WORKER/"freeze.json"
    assert digest(freeze)==plan["worker_freeze"]
    worker=json.loads(freeze.read_bytes())
    assert worker["parent"]==plan["parent"]==digest(DIP/"wave9/seal.json")
    assert worker["candidate"]==plan["candidate"]
    for name,h in worker["runtime"].items():assert digest(WORKER/name)==h,name
    held=worker_scores()
    put(HERE/"wave14-candidates.json",encode(dict(worker=digest(freeze),parent=worker["parent"],
        routine=digest(HERE/"compare_origin.py"),plan=digest(PLAN),maps=digest(FRESH/"manifest.json"),worker_hold=held)))


class Actors:
    def __init__(self):
        sys.path.insert(0,str(DIP/"wave9"))
        from first_combined import Solver
        self.first=Solver(ROOT,False)
        spec=importlib.util.spec_from_file_location("registered_origin",WORKER/"inverse_policy.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.origin=module.load()

    def scores(self,view,pair,mode):
        return self.first.scores(view,pair) if mode=="first" else self.origin.scores(view,pair)


def worker_scores():
    scores={}
    for name in ("first","second"):
        src=WORKER/("held-"+name+".jsonl")
        batch=[json.loads(line) for line in src.read_bytes().splitlines()]
        assert len(batch)==len({r["geometry"] for r in batch})==100
        scores[name]=[sum(r["runs"][m]["status"]=="SUCCESS" for r in batch) for m in ("parent","rank-mid")]
    differences=[b-a for a,b in scores.values()]
    assert min(differences)>=0 and sum(differences)>0,scores
    return scores


def decide():
    stats={}
    for block in ("dev","1","2","3","4"):
        logs=[json.loads(p.read_bytes()) for p in sorted((HERE/"origin-central"/block).glob("*.json"))]
        assert len(logs)==len({r["geometry"] for r in logs})==100
        assert all(r["registration"]==digest(HERE/"wave14-candidates.json") for r in logs)
        if block=="dev":
            old={r["geometry"]:r["actions"] for r in map(json.loads,(HERE/"first-central/first/dev.jsonl").read_bytes().splitlines())}
            assert all(r["runs"]["first"]["actions"]==old[r["geometry"]] for r in logs)
        pairs=[[r["runs"][m]["outcome"]=="SUCCESS" for m in MODES] for r in logs]
        stats[block]=dict(first=sum(a for a,b in pairs),origin=sum(b for a,b in pairs),
                          gained=sum(b and not a for a,b in pairs),lost=sum(a and not b for a,b in pairs))
    delta=[stats[b]["origin"]-stats[b]["first"] for b in ("1","2","3","4")]
    ok=sum(delta)>=4 and min(delta)>=-4 and stats["dev"]["origin"]>=87
    put(HERE/"wave14-decision.json",encode(dict(scores=stats,promoted=ok,
        registered=digest(HERE/"wave14-candidates.json"),parent_dev_exact=100)))
    print(stats,ok,flush=True)
    if not ok:return
    # Rebase the worker's normal-entry seal after it has independently reproduced its training receipt.
    prior=DIP/"origin/inverse-history/seal.json"
    spec=json.loads(prior.read_bytes())
    assert digest(prior.parent/"freeze.json")==json.loads(PLAN.read_bytes())["worker_freeze"]
    assert spec["smoke"]["n"]==100 and digest(prior.parent/spec["smoke"]["sequences"])==spec["smoke"]["sha256"]
    folder=HERE/"wave14"
    folder.mkdir(exist_ok=True)
    def rebase(path):return os.path.relpath((prior.parent/path).resolve(),DIP/"wave14").replace("\\","/")
    files={rebase(n):h for n,h in spec["files"].items()}
    for n,h in spec["files"].items():assert digest((prior.parent/n).resolve())==h
    extras={rebase(n):h for n,h in spec["extra_train"].items()}
    for n,r in json.loads((FRESH/"manifest.json").read_bytes())["banks"].items():
        extras["../development-fourteen/"+n]=r["sha256"]
    put(folder/"selection.json",encode(dict(family="rank-mid",source=digest(prior),
        decision=digest(HERE/"wave14-decision.json"))))
    files["selection.json"]=digest(folder/"selection.json")
    put(folder/"seal.json",encode(dict(entry=spec["entry"],weights=rebase(spec["weights"]),
        pythonpath=[rebase(n) for n in spec["pythonpath"]],files=files,extra_train=extras)))
    print(digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("operation")
    act=ap.parse_args().operation
    register()
    if act=="decide":decide()
    elif act!="freeze":
        controller=Actors()
        for block in act.split(","):trial(block,controller,MODES,"development-fourteen","origin-central","wave14-candidates.json")
