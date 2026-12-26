"""Wave4 reference, registered training banks and physical episode snapshots."""
from copy import copy
from hashlib import sha256
import itertools
import json
from service_runtime import HERE,ROOT,SUITE,MOVES,Move,np,torch,pair,legal,stage,wave,coverage,destination
DATA=ROOT/"results/E-0016"
from maze.environment import Environment,Status
from maze.levels import Level

def clone(env):
    other=copy(env)
    other._memory=copy(env._memory)
    return other

def make_env(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])),health_period=2)

def rows(split):
    archive={}
    if split in ("fit","pick"):
        src=SUITE/"fuelreturn"/("selection-"+split)
        cfg=json.loads((SUITE/"fuelreturn/weights.json").read_bytes())["weights"]
        idx=json.loads(src.with_name(src.name+"-summary.json").read_bytes())["candidates"].index(cfg)
        archive={z["geometry"]:z["results"][idx] for l in src.with_suffix(".jsonl").read_bytes().splitlines() if (z:=json.loads(l))}
        path=DATA/"data/train.jsonl"
        with path.open("rb") as stream:
            found=[z for l in stream if (z:=json.loads(l))["geometry"] in archive]
    else:
        if split=="large":
            path=DATA/"sequence/spatial/large.jsonl"; start,stop=0,8000
        elif split=="seq":
            path=DATA/"sequence/train.jsonl";start,stop=400,600
        elif split=="seq2":
            path=DATA/"sequence/train.jsonl";start,stop=1000,1100
        elif split=="dev":
            path=DATA/"data/dev.jsonl";start,stop=0,100
        else:
            raise ValueError(split)
        with path.open("rb") as stream:
            found=[json.loads(l) for l in itertools.islice(stream,start,stop)]
    found.sort(key=lambda r:sha256(("single-service-v1"+r["geometry"]).encode()).hexdigest())
    return found,archive

def encode(env,actions):
    return dict(status=env.status.name,actions="".join(map(str,actions)),steps=env.steps,
                fuel=env.fuel,health=env.health,refuels=env.refuels,repairs=env.repairs)

def truth_kind(env):
    return "F" if env.refuels and not env.repairs else "R" if env.repairs and not env.refuels else None

