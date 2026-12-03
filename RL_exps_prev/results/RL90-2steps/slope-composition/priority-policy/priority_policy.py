"""Stationary composition of immutable proposals on one shared ordinary sensor history."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import importlib,json,os,sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
RUN=DIP/'results/RL90-2steps';C=RUN/'composition-registration.json';F=RUN/'mandatory-descent/critical-fuel/choice.json';W=RUN/'wave9/selection.json'
sys.path.insert(0,str(DIP))
import numpy as np
from maze.interface import Move
MOVES=tuple(Move);METHODS=('W9','F','C','F-first','C-first');MEMBERS=('origin','capacity','h24')
def digest(p):return sha256(p.read_bytes()).hexdigest()
@lru_cache(1)
def components():
    comp=importlib.import_module('results.RL90-2steps.composition_entry');comp.load(C.read_bytes())
    slope=importlib.import_module('results.RL90-2steps.mandatory-descent.critical-fuel.control')
    params=json.loads(F.read_bytes());assert digest(F)=='8763a8f5fd071aa95115b3946eef29aee7f9c2726850d25eb8141e157c646e5f' and params['threshold']==.10
    return comp,slope.Public(params,mode='slope')
@lru_cache(8192)
def proposals(v,h):
    comp,fuel=components();z=comp.proposals(v,h,MEMBERS);w=int(z['w9']);c=comp.combine(w,[z[k] for k in MEMBERS])
    # The published public F controller itself computes its certificate and fixed slope head.
    f=int(fuel.scores(v,h).argmax())
    return w,f,int(c)
def decisions(w,f,c):return w,f,c,(f if f!=w else c),(c if c!=w else f)
class Controller:
    def __init__(self,mode='F-first'):self.index=METHODS.index(mode);self.previous=(None,None)
    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        a=decisions(*proposals(v,h))[self.index];return (np.arange(8)==a).astype(float)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]
def load(weights):
    cfg=json.loads(weights);assert cfg['mode']=='F-first' and cfg['slope_mode']=='slope'
    assert cfg['sources']=={'W9':digest(W),'F':digest(F),'C':digest(C)};components()
    return Controller(cfg['mode'])
