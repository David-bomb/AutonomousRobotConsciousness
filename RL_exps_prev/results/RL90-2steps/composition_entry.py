"""Combine three frozen ordinary-input proposals, with one shared pair of true previous readings."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
RUN=ROOT/"results/RL90-2steps"
MODULE="results.RL90-2steps."
SOURCES=("origin/inverse-history/seal.json","capacity-filter/paired-history/freeze.json",
         "belief-rollout/closed-loop-worlds/seal.json")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_sources():
    manifest={}
    for name in SOURCES:
        path=RUN/name;spec=json.loads(path.read_bytes());manifest[name]=checksum(path)
        for n,h in spec["files"].items():
            assert checksum((path.parent/n).resolve())==h,(name,n)
        for n,h in spec.get("parent_files",{}).items():assert checksum(ROOT/n)==h,(name,n)
    return manifest


@lru_cache(1)
def modules():
    sys.path.insert(0,str(ROOT))
    origin_entry=importlib.import_module(MODULE+"origin.inverse-history.inverse_entry")
    origin=origin_entry.load((RUN/"origin/inverse-history/selection.json").read_bytes()).policy
    paired=importlib.import_module(MODULE+"capacity-filter.paired-history.paired")
    belief=importlib.import_module(MODULE+"belief-rollout.closed-loop-worlds.belief_rollout_entry")
    return origin,paired,belief


def combine(base,actions):
    votes=Counter(a for a in actions if a!=base)
    if not votes:return base
    ranked=votes.most_common(2)
    return ranked[0][0] if len(ranked)==1 or ranked[0][1]>ranked[1][1] else base


def proposals(v,pair,required):
    origin,paired,belief=modules()
    q=origin.runtime.scores(v,pair);own=int(q.argmax());out={"w9":own}
    if "origin" in required:
        out["origin"]=int(origin.scores(v,pair).argmax()) if origin.runtime.eligible(v) else own
    if "capacity" in required:
        s=paired.assess(v,pair,own)
        out["capacity"]=s["fields"]["policy"]["selected"] if s else own
    if "h24" in required:
        out["h24"]=belief._impl.action(v,pair,24,.5)
    return out


class Controller:
    def __init__(self):
        self.previous=(None,None)

    def scores(self,v):
        pair=self.previous if v.last_move is not None else (None,None)
        self.previous=(v.fuel_distance,v.repair_distance)
        actions=proposals(v,pair,("origin","capacity","h24"))
        chosen=combine(actions["w9"],[actions[k] for k in ("origin","capacity","h24")])
        return np.equal(np.arange(8),chosen).astype(float)


def load(blob):
    spec=json.loads(blob)
    assert spec["sources"]=={name:checksum(RUN/name) for name in SOURCES}
    assert spec["entry"]==checksum(Path(__file__))
    return Controller()
