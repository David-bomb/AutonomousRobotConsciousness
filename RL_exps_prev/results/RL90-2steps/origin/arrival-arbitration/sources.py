"""Three frozen scorers, all stateless when supplied with an observation and two previous readings."""
from functools import lru_cache
from importlib import import_module
import os
if __package__:
    from .banks import DIP,HERE,RUN
else:
    from banks import DIP,HERE,RUN
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
import numpy as np
import torch
torch.set_num_threads(1)
from maze.interface import Move
from maze.grid import destination
from maze.environment import Status,Environment
from maze.levels import Level
MOVES=tuple(Move)

@lru_cache(1)
def policies():
    wave9=import_module("results.RL90-2steps.wave9.first_combined")
    first=wave9.load((RUN/"wave9/selection.json").read_bytes()).solver
    assert first.top is None
    wave6=import_module("results.RL90-2steps.wave6.final_entry")
    opening=wave6.load((RUN/"wave6/selection.json").read_bytes())
    margin=import_module("results.RL90-2steps.margins.arrival-margin.arrival_policy")
    safe=margin.load((RUN/"margins/arrival-margin/frozen.pt").read_bytes())
    assert safe.config==[4.2,.13,.50,.18,.52,2] or tuple(safe.config)==(4.2,.13,.50,.18,.52,2)
    return first,opening,margin,safe

def q9(v,pair):
    return policies()[0].scores(v,pair)

def q6(v,pair):
    model=policies()[1]
    return model.score(v,pair,model.parameters)[0]

def safe_q(v,pair):
    first,_,margin,safe=policies()
    if not first.first.active(v):
        return margin.reference(v,pair)
    return margin.adjust(v,pair,margin.predictions(safe.net,v,pair,safe.cal),safe.config)

def env_for(row):
    level=Level.parse("\n".join([row["name"],f"{row['fuel']} {row['health']}",*row["grid"]]))
    return Environment(level,health_period=2)

def active(v):
    return policies()[0].first.active(v)

def same_inactive_opening(v):
    # Opening id=1 has scope=0 and applies its head only below stocks 95 and at most 35 known cells.
    # Otherwise the registered sources call the identical early/late and fuelreturn functions.
    return not active(v) and (max(v.fuel,v.health)>=95 or
            sum(len(line)-line.count("?") for line in v.memory)>35)

def choices(v,pair):
    return [np.asarray(f(v,pair)) for f in (q9,q6,safe_q)]
