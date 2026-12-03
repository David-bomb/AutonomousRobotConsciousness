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
@lru_cache(12000)
def proposal(v,old):
    own=w9(v,old)
    if None in old or v.last_move is None or not v.moved or not v.fuel_distance:return own,0.,False
    x,m,leg=walk.inputs(v,old);fe=grammar.augmented(grammar.effects(v,old),x);coef,mean,scale=grammar.ranker()
    raw=np.clip((fe-mean)/scale,-8,8)@coef[:-1]+coef[-1];p=1/(1+np.exp(-np.clip(raw,-50,50)));allowed=np.asarray(leg,bool)&(m[:,0]>0)
    if not allowed.any():return own,0.,False
    a=int(np.where(allowed,raw,-1e20).argmax());return a,float(p[a]-p[own]),True
def eligible(v,old,slack):return None not in old and v.moved and 1<=v.fuel_distance<=24 and gate(v,slack,True) and len(legal(v))>=2
def rows(i):return list(map(json.loads,(HERE/f"bank-{i}.jsonl").read_bytes().splitlines()))
def reset_cache():w9.cache_clear();proposal.cache_clear()
