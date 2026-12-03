from pathlib import Path
import hashlib,importlib,json,os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
HERE=Path(__file__).resolve().parent;DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
LAB=next((p for p in HERE.parents if (p/"orchestrator").is_dir()),Path(os.environ.get("LAB_ROOT","C:/Users/David/pers_projects/Codex_research_lab")))
RUN=DIP/"results/RL90-2steps";SURVEY=RUN/"survey";ANCESTOR=RUN/"policy-history/replay-origins"
sys.path.insert(0,str(DIP))
base=importlib.import_module("results.RL90-2steps.policy-history.replay-origins.common")
evidence=importlib.import_module("results.RL90-2steps.policy-history.replay-origins.evidence")
history=importlib.import_module("results.RL90-2steps.policy-history.replay-origins.history")
env,step,legal,q9,read,write,sha=base.env,base.step,base.legal,base.q9,base.read,base.write,base.sha
Status,MOVES,snapshot,restore=base.Status,base.MOVES,base.snapshot,base.restore
sys.path.insert(0,str(SURVEY))
capacity=importlib.import_module("capacity_causal")
assert Path(capacity.__file__).resolve()==(SURVEY/"capacity_causal.py").resolve()
EXTERNAL=HERE/"inputs/ordinary-labelled-train.json" if (HERE/"inputs/ordinary-labelled-train.json").exists() else LAB/"projects/diplom-rl90-belief-rollout/closed-loop-worlds/ordinary-labelled-train.json"
def digest(data):return hashlib.sha256(data).hexdigest()
def query_key(v,old):return digest(json.dumps([snapshot(v),old],separators=(",",":")).encode())
