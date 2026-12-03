"""Ordinary-observation interface and the sealed wave4 scoring dependency."""
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
SUITE=ROOT/"results/RL90-2steps"
sys.path[:0]=[str(ROOT),str(SUITE/"wave4"),str(SUITE/"fuelreturn")]
import numpy as np
import torch
torch.set_num_threads(1)
from maze.grid import destination
from maze.interface import Move

# The external wave4 loader selects its original path head at import time.
previous_flags={k:os.environ.pop(k) for k in ("RL90_COUPLED","RL90_POSTERIOR") if k in os.environ}
try:
    import rl90_wave4
    from fuel_policy import coverage
finally:
    os.environ.update(previous_flags)
MOVES=tuple(Move)

@lru_cache(maxsize=1)
def wave():
    seal=SUITE/"wave4/seal.json"
    assert sha256(seal.read_bytes()).hexdigest()=="51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3"
    return rl90_wave4.load((SUITE/"fuelreturn/weights.json").read_bytes()).policy

def pair(v):return v.fuel_distance,v.repair_distance

def legal(v):
    return np.asarray([destination(v.window,(1,1),m) is not None for m in MOVES])

def stage(v):
    f,r=coverage(v.memory)
    if f==9 and r<9 and v.fuel>=70:return "F"
    if r==9 and f<9 and v.health>=70:return "R"
    return None
