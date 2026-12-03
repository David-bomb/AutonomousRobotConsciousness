from pathlib import Path
import importlib
import os
import sys
import hashlib
import json

HERE=Path(__file__).resolve().parent
LAB=next((p for p in HERE.parents if (p/"orchestrator").is_dir()),Path(os.environ.get("CODEX_LAB_ROOT","C:/Users/David/pers_projects/Codex_research_lab")))
DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
RUN=DIP/"results/RL90-2steps"
FRESH=LAB/"projects/diplom-rl90-time-reserve/delay-values/fresh"
SURVEY=RUN/"survey"
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[name]="1"
sys.path.insert(0,str(DIP))
base=importlib.import_module("results.RL90-2steps.geodesics.geodesic-fuel.common")
env,step,legal,q9,write,read,sha=base.env,base.step,base.legal,base.q9,base.write,base.read,base.sha
MOVES,Status,snapshot,restore=base.MOVES,base.Status,base.snapshot,base.restore
FAMILIES=("branching","corridors","loops","rooms")
def split(g):
    return "validation" if int(hashlib.sha256(("inpaint-split|"+g).encode()).hexdigest()[:8],16)%10==0 else "train"
