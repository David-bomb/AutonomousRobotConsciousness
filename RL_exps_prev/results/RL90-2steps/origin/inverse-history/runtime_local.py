"""Frozen parent policy under its ordinary stateless scoring API."""
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
SUITE=ROOT/"results/RL90-2steps"
sys.path[:0]=[str(ROOT),str(SUITE/"wave9"),str(SUITE/"transfer/first-choice")]
import first_policy as fp
import first_combined
import numpy as np
import torch
torch.set_num_threads(1)
from maze.grid import destination
from maze.interface import Move,Observation
MOVES=tuple(Move)
def previous(v):return v.fuel_distance,v.repair_distance
@lru_cache(1)
def parent():
    assert sha256((SUITE/"wave9/seal.json").read_bytes()).hexdigest()=="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca"
    return first_combined.load((SUITE/"wave9/selection.json").read_bytes()).solver
def scores(v,h):return parent().scores(v,h)
def legal(v):return np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
def eligible(v):
    return v.last_move is not None and max(v.fuel,v.health)<84 and max(fp.coverage(v.memory))<9 and legal(v).sum()>=2
