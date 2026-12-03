from pathlib import Path
from itertools import islice
import os,sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
RL=ROOT/'results/RL90-2steps'
sys.path[:0]=[str(RL/'wave4'),str(RL/'fuelreturn'),str(ROOT)]
from rl90_wave4 import load as load4
from maze.interface import Move
from maze.environment import Environment,Status
from maze.levels import Level
MOVES=tuple(Move)
def base():
    import torch
    torch.set_num_threads(1)
    return load4((RL/'fuelreturn/weights.json').read_bytes()).policy

def env_for(r):return Environment(Level.parse('\n'.join([r['name'],f"{r['fuel']} {r['health']}",*r['grid']])),health_period=2)
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8');tmp.replace(path)
def bank(name):
    paths={'large':'sequence/spatial/large','original':'data/train','sequence':'sequence/train','dev':'data/dev'}
    with (ROOT/'results/E-0016'/(paths[name]+'.jsonl')).open(encoding='utf8') as stream:
        return [json.loads(s) for s in islice(stream,8000 if name=='large' else None)]

def select(name,offset,count):
    if count%4:raise ValueError(count)
    rows=bank(name); result=[]
    for tier in ['H1','H2','H3','H4']:
        bucket=sorted([r for r in rows if r['tier']==tier],key=lambda r:hashlib.sha256(('transfer-topology-v1:'+r['geometry']).encode()).hexdigest())
        result.extend(bucket[offset:offset+count//4])
    assert len(result)==count
    return [result[k*count//4+j] for j in range(count//4) for k in range(4)]
