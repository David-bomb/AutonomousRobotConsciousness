"""Diagnostic ordinary-input policies for comparing the two last-exit action rules."""
from functools import lru_cache
import importlib,importlib.util,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));sys.path.insert(0,str(DIP))
spec=importlib.util.spec_from_file_location('_witness_exit_frontier',P/'frontier.py')
frontier=importlib.util.module_from_spec(spec);spec.loader.exec_module(frontier)
@lru_cache(1)
def baseline():
    pkg=importlib.import_module('results.RL90-2steps.wave9.first_combined')
    return pkg.load((DIP/'results/RL90-2steps/wave9/selection.json').read_bytes()).solver
@lru_cache(8192)
def base_scores(v,previous):return baseline().scores(v,previous)
@lru_cache(2048)
def choices(v):
    w=len(v.memory[0]);h=len(v.memory);x,y=v.position;p=x+w*y;b=p+v.dx+w*v.dy
    meta,rows,cc,pairs=frontier.query(''.join(v.memory).encode(),w,h,p,b,v.fuel,v.health)
    if meta[0]!=2:return None,None
    no=frontier.rank(rows);bound=frontier.rank([r for r in rows if r[6]])
    return (no[7] if no else None),(bound[7] if bound else None)
class Controller:
    def __init__(self,mode):self.mode=mode;self.previous=(None,None)
    def scores(self,v):
        old=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        q=base_scores(v,old).copy()
        if self.mode=='wave9':return q
        a=choices(v)[self.mode=='bounded']
        if a is not None and int(q.argmax())!=a:q[a]=float(q.max())+1.
        return q
def load(blob):
    c=json.loads(blob);assert c['mode'] in ('bounded','topology','wave9') and c['status']=='diagnostic'
    return Controller(c['mode'])
