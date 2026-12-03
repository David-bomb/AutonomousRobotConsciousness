from functools import lru_cache
from pathlib import Path
import hashlib
import importlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
DIP = Path(os.environ.get("DIPLOM_ROOT", "C:/Users/David/University/Diplom"))
RUN = DIP / "results/RL90-2steps"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(DIP))
base = importlib.import_module("results.RL90-2steps.geodesics.geodesic-fuel.common")
env, step, q9, write, read, sha = base.env, base.step, base.q9, base.write, base.read, base.sha
snapshot, restore, legal, MOVES, Status = base.snapshot, base.restore, base.legal, base.MOVES, base.Status

def fold(geometry):
    n = int(hashlib.sha256(("gauge-message-v1|" + geometry).encode()).hexdigest()[:8], 16) % 10
    return "test" if n == 0 else "valid" if n == 1 else "train"
