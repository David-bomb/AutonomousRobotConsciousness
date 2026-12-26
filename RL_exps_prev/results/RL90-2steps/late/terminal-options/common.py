"""Frozen parent, ordinary late scores and physical environment for training."""
import os,sys,json
from copy import copy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
HERE=Path(__file__).resolve().parent;SUITE=ROOT/"results/RL90-2steps"
sys.path[:0]=[str(ROOT),str(SUITE/"wave9"),str(SUITE/"transfer/first-choice")]
import numpy as np
import torch
torch.set_num_threads(1)
import first_combined,first_policy
from runtime import late
from release_phase import fields,inferred
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
if not __package__:
    # Research scripts also have local modules named trials; the external
    # first-choice dependency exposes a different module with the same name.
    sys.path.insert(0,str(HERE))
MOVES=tuple(Move)
def previous(v):return v.fuel_distance,v.repair_distance
@lru_cache(1)
def wave():
    assert sha256((SUITE/"wave9/seal.json").read_bytes()).hexdigest()=="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca"
    return first_combined.load((SUITE/"wave9/selection.json").read_bytes()).solver
def env(r):return Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])),health_period=2)
def clone(e):
    c=copy(e);c._memory=copy(e._memory);return c
def advance(e,a):h=previous(e.view);e.step(MOVES[a]);return h
def prefix(r,actions):
    e=env(r);h=(None,None)
    for a in actions:h=advance(e,a)
    return e,h
def parent_action(v,h):return int(wave().scores(v,h).argmax())
