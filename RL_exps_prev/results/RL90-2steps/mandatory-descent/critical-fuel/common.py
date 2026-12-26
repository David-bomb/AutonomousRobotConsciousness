from functools import lru_cache
from pathlib import Path
import json,os,importlib,sys
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
HERE=Path(__file__).resolve().parent;DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
LAB=next((p for p in HERE.parents if (p/"orchestrator").is_dir()),Path(os.environ.get("LAB_ROOT","C:/Users/David/pers_projects/Codex_research_lab")))
RUN=DIP/"results/RL90-2steps";SURVEY=RUN/"survey";sys.path.insert(0,str(DIP))
base=importlib.import_module("results.RL90-2steps.geodesics.geodesic-fuel.common")
env,step,restore,snapshot,legal,read,write,sha=base.env,base.step,base.restore,base.snapshot,base.legal,base.read,base.write,base.sha
MOVES,Status=base.MOVES,base.Status;sys.path.insert(0,str(SURVEY));import numpy as np
grammar=importlib.import_module("walk_grammar");walk=importlib.import_module("fuel_walk_policy")
gate=importlib.import_module("fuel_gate").gate
@lru_cache(24000)
def w9(v,old):return int(base.q9(v,old).argmax())
def rows(i):return list(map(json.loads,(HERE/f"bank-{i}.jsonl").read_bytes().splitlines()))
def reset_cache():w9.cache_clear()
