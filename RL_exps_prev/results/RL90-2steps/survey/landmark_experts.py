"""Compare route experts and their compositions using only fixed, public landmark geometry."""
from functools import lru_cache
from importlib import import_module
from hashlib import sha256
import json
import sys

from composed import HERE, scores as composed_scores, late_scores, correction
from opening_model import scores as opening_scores, options as opening_options
from grammar_policy import scores as grammar_scores, options as grammar_options


def options():
    return [(name,joint) for name in ("head","risk","pilot","grammar","opening") for joint in (False,True)]


@lru_cache(1)
def topology():
    local=HERE.parent.parent/"diplom-rl90-transfer/topology/freeze-joint"
    folder=local if local.is_dir() else HERE.parent/"transfer/topology/primary"
    seal=folder/"seal.json"
    assert sha256(seal.read_bytes()).hexdigest()=="e4ca1a72ef56b2c395f9c3848d4faba12b81591cb33125b122c058eab33d1080"
    for name,expected in json.loads(seal.read_bytes())["files"].items():
        assert sha256((folder/name).read_bytes()).hexdigest()==expected
    sys.path.insert(0,str(folder.parent))
    return import_module(folder.name+".topology")


@lru_cache(2048)
def joint_evidence(view,previous):
    return topology().prepare(view,previous,"jointPlan")


@lru_cache(4096)
def original_scores(view,previous,name):
    if name=="grammar":
        return grammar_scores(view,previous,grammar_options()[7])[0]
    if name=="opening":
        return opening_scores(view,previous,opening_options()[1])[0]
    return composed_scores(view,previous,(name,1))[0]


def scores(view,previous,parameters):
    tail=late_scores(view,previous,1)
    if tail is not None:
        return correction().adjust(view,previous,tail,True),True
    name,joint=parameters
    base=original_scores(view,previous,name)
    if joint:
        base=topology().adjustment(view,base,joint_evidence(view,previous),"jointPlan",previous)
    return base,False


def descriptors(memory,goal):
    h,w=len(memory),len(memory[0])
    points={k:[] for k in "FR"}
    for y,row in enumerate(memory):
        for x,tile in enumerate(row):
            if tile in points:points[tile].append((x,y))
    return static_features(w,h,*sorted(points["F"]),*sorted(points["R"]),goal)


@lru_cache(1024)
def static_features(w,h,f1,f2,r1,r2,goal):
    def length(a,b):
        return abs(a[0]-b[0])+abs(a[1]-b[1])
    cross=sorted(length(f,r) for f in (f1,f2) for r in (r1,r2))
    fuel_goal=sorted(length(f,goal) for f in (f1,f2))
    repair_goal=sorted(length(r,goal) for r in (r1,r2))
    return (min(w,h),max(w,h),abs(w-h),length(f1,f2),length(r1,r2),*cross,
            *fuel_goal,*repair_goal,fuel_goal[0]-repair_goal[0],
            min(length(f,goal)+min(length(f,r) for r in (r1,r2)) for f in (f1,f2)),
            min(length(r,goal)+min(length(r,f) for f in (f1,f2)) for r in (r1,r2)))
