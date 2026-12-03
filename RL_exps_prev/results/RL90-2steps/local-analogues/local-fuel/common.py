from pathlib import Path
import hashlib,importlib,json,os,sys
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
HERE=Path(__file__).resolve().parent;DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
LAB=next((p for p in HERE.parents if (p/"orchestrator").is_dir()),Path(os.environ.get("LAB_ROOT","C:/Users/David/pers_projects/Codex_research_lab")))
RUN=DIP/"results/RL90-2steps";SURVEY=RUN/"survey";SOURCE=DIP/"results/E-0016/sequence/spatial/large.jsonl"
sys.path.insert(0,str(DIP))
base=importlib.import_module("results.RL90-2steps.geodesics.geodesic-fuel.common")
env,step,restore,snapshot,legal,q9,read,write,sha=base.env,base.step,base.restore,base.snapshot,base.legal,base.q9,base.read,base.write,base.sha
Status,MOVES=base.Status,base.MOVES
sys.path.insert(0,str(SURVEY))
SEEDS={f"bank-{i}":893351000+i for i in range(101,110)}
def rows(stage):return list(map(json.loads,(HERE/(stage+".jsonl")).read_bytes().splitlines()))
