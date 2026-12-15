"""Reference physical task and authorized early/late score modules."""
import os,sys,json
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
ROOT=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
for p in (ROOT,HERE.parent/'survey',HERE.parent/'departure'):sys.path.insert(0,str(p))
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
from release_phase import load
import numpy as np
MOVES=tuple(Move)
@lru_cache(maxsize=1)
def frozen_head():
    import path_model
    if path_model.native!='paths.dll':
        import ctypes
        import importlib.util
        spec=importlib.util.spec_from_file_location('_fuelreturn_frozen_paths',path_model.__file__)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.lib=ctypes.CDLL(str(HERE.parent/'survey/paths.dll'))
        module.lib.read_paths.argtypes=[ctypes.c_char_p]
        module.lib.path_votes.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*4),module.integer,module.integer,module.integer,np.ctypeslib.ndpointer(np.float64)]
        module.lib.path_votes.restype=None
    else:module=path_model
    return module.PathHead(HERE.parent/'survey/path-head.pt')
@lru_cache(maxsize=8192)
def frozen_posteriors(v,pair):return frozen_head().estimate(v,pair)
def early_score(v,pair):
    mask,own,viable,preference,gradient=frozen_posteriors(v,pair)
    distance=np.array([v.fuel_distance,v.repair_distance],float);stock=np.array([v.fuel,2*v.health-1],float)
    priority=-(stock-distance)/5
    priority+=.8*np.clip((stock[::-1]-2*distance-distance[::-1])/8,-3,3)
    priority[distance==0]=-100
    mix=np.exp(np.clip(priority-priority.max(),-30,0));mix/=mix.sum()
    pref=np.exp((preference-preference[mask].max()).clip(-20,0))
    q=.8*(gradient@mix)+.7*viable+.3*pref;q[own]+=.52
    return np.where(mask,q,-1.e6)
@lru_cache(maxsize=1)
def late():return load()
def scores(v,pair):
    q=late().decide(v,pair)
    return (early_score(v,pair),False) if q is None else (q,True)
def bank(name):
    if name=='dev':p=ROOT/'results/E-0016/data/dev.jsonl';lo,hi=0,100
    elif name in ('A','B'):
        p=ROOT/'results/E-0016/sequence/spatial/large.jsonl';lo=9000+100*(name=='B');hi=lo+100
    else:
        p=ROOT/'results/E-0016/data/train.jsonl';lo,hi={'fit':(200,400),'pick':(500,600)}[name]
    with p.open(encoding='utf8') as s:
        from itertools import islice
        a=[json.loads(l) for l in islice(s,lo,hi)]
    return [a[offset+25*t+j] for offset in range(0,len(a),100) for j in range(25) for t in range(4)]
def env_for(r):
    return Environment(Level.parse('\n'.join([r['name'],f"{r['fuel']} {r['health']}",*r['grid']])),health_period=2)
def save(path,obj):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8');p.replace(path)
