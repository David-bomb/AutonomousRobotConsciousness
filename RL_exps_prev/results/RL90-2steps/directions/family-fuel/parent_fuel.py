"""Load the fixed wave9 policy and its public feasibility functions."""
import os,sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
SUITE=ROOT/'results/RL90-2steps';sys.path[:0]=[str(ROOT),str(SUITE/'wave9'),str(SUITE/'transfer/first-choice')]
import torch
torch.set_num_threads(1)
import first_combined,first_policy
from survival import admissible
from release_phase import fields
from maze.interface import Move
sys.path.insert(0,str(HERE));MOVES=tuple(Move)
PARENT='a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca'
@lru_cache(1)
def wave():
    if sha256((SUITE/'wave9/seal.json').read_bytes()).hexdigest()!=PARENT:raise ValueError('Different wave9 seal')
    return first_combined.load((SUITE/'wave9/selection.json').read_bytes()).solver
