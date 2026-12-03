"""Ordinary observation dependencies and the frozen eight-score wave9 solver."""
import os,sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
SUITE=ROOT/'results/RL90-2steps';sys.path[:0]=[str(ROOT),str(SUITE/'wave9'),str(SUITE/'transfer/first-choice')]
import numpy as np
import torch
torch.set_num_threads(1)
import first_combined,first_policy
from release_phase import fields,inferred
from maze.interface import Move
MOVES=tuple(Move)
@lru_cache(1)
def wave():
    if sha256((SUITE/'wave9/seal.json').read_bytes()).hexdigest()!='a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca':
        raise ValueError('Different wave9 seal')
    return first_combined.load((SUITE/'wave9/selection.json').read_bytes()).solver
