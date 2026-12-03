"""Replicate a frozen 24-turn ordinary-observation policy after its two primary cold banks qualify."""
import argparse
import importlib.util
import json
import os
from compare_probe import trial
from prepare_wave3 import HERE,DIP,digest,encode,put
from transfer_selected import decide

PLAN=HERE/"belief-rollout-transfer-plan.json"
REG=HERE/"wave70-candidates.json"
REMOTE=DIP/"belief-rollout/closed-loop-worlds"
LOCAL=HERE.parent/"diplom-rl90-belief-rollout/closed-loop-worlds"
if not LOCAL.is_dir():LOCAL=REMOTE
SEAL="d15ce3f1bddfaf8529551d7c4ad07e4a154852b9c69a6f572dd589a0d2faac60"
FAMILY="belief-rollout"


def verify():
    assert digest(LOCAL/"seal.json")==SEAL
    spec=json.loads((LOCAL/"seal.json").read_bytes())
    for name,expected in spec["files"].items():
        source=(REMOTE if name.startswith("../") else LOCAL)/name
        assert digest(source)==expected,name
    assert digest(DIP/"wave9/seal.json")==json.loads(PLAN.read_bytes())["parent"]
    return spec


def register():
    verify()
    scores=[]
    prior={}
    for block in ("first","second"):
        path=LOCAL/f"cold-{block}-results.json";data=json.loads(path.read_bytes())
        prior[block]=digest(path)
        scores.append((data["wave9"]["success"],data["H24"]["success"]))
    delta=[new-old for old,new in scores]
    assert sum(delta)>=4 and min(delta)>=0,("Primary paired gate",scores)
    manifest=HERE/"transfer-banks-70/manifest.json"
    sep=HERE/"late-map-separation.json";audit=json.loads(sep.read_bytes())
    assert audit["pairwise_overlap"]==0
    for name,info in json.loads(manifest.read_bytes())["banks"].items():
        a=audit["blocks"]["transfer-banks-70/"+name]
        assert a["sha256"]==info["sha256"] and a["unique"]==100 and not a["in_earlier_inventory"]
    put(REG,encode(dict(family=FAMILY,seal=SEAL,prior=prior,paired=scores,plan=digest(PLAN),
        routine=digest(HERE/"replicate_belief.py"),trial=digest(HERE/"compare_probe.py"),
        banks=digest(manifest),separation=digest(sep))))


class Actors:
    def __init__(self,spec):
        lib=importlib.util.spec_from_file_location("frozen_belief_entry",LOCAL/spec["entry"])
        self.entry=importlib.util.module_from_spec(lib);lib.loader.exec_module(self.entry)
        self.blob=(LOCAL/spec["weights"]).read_bytes();self.controller=None

    def scores(self,v,pair,mode):
        if mode=="first":return self.entry._core.parent().scores(v,pair)
        if pair==(None,None):self.controller=self.entry.load(self.blob)
        assert self.controller is not None
        self.controller.pair=pair
        return self.controller.scores(v)


def seal(spec):
    decision=HERE/"wave70-decision.json"
    if json.loads(decision.read_bytes())["promoted"]!=FAMILY:return
    folder=HERE/"wave70";folder.mkdir(exist_ok=True)
    def rebase(n):return os.path.relpath((REMOTE/n).resolve(),DIP/"wave70").replace(os.sep,"/")
    files={rebase(n):h for n,h in spec["files"].items()}
    extra={}
    for block in ("pick","first","second"):
        name=block+"-maps.jsonl";put(folder/name,(LOCAL/name).read_bytes());extra[name]=digest(folder/name)
    for n,row in json.loads((HERE/"transfer-banks-70/manifest.json").read_bytes())["banks"].items():
        extra["../transfer-banks-70/"+n]=row["sha256"]
    for n,h in json.loads((DIP/"wave9/seal.json").read_bytes())["extra_train"].items():
        extra[os.path.relpath((DIP/"wave9"/n).resolve(),DIP/"wave70").replace(os.sep,"/")]=h
    put(folder/"selection.json",encode(dict(decision=digest(decision),original=SEAL)))
    files["selection.json"]=digest(folder/"selection.json")
    put(folder/"seal.json",encode(dict(entry="belief_rollout_entry",weights=rebase(spec["weights"]),
        pythonpath=[rebase(".")],files=files,extra_train=extra)))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("phase");phase=parser.parse_args().phase
    if phase=="register":register()
    else:
        spec=verify();reg=json.loads(REG.read_bytes())
        assert reg["routine"]==digest(HERE/"replicate_belief.py") and reg["trial"]==digest(HERE/"compare_probe.py")
        assert reg["banks"]==digest(HERE/"transfer-banks-70/manifest.json") and reg["plan"]==digest(PLAN)
        if phase=="decide":
            decide(70,FAMILY);seal(spec)
        else:
            ctrl=Actors(spec)
            for block in phase.split(","):
                assert block in ("dev","1","2","3","4")
                trial(block,ctrl,("first",FAMILY),"transfer-banks-70","transfer-runs-70",REG.name)
