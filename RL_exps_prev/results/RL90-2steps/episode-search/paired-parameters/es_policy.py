"""Stationary observation-action features and eight episode-level parameters."""
from functools import lru_cache
from pathlib import Path
import ctypes,json,os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
BASE=DIP/'results/RL90-2steps/wave9';sys.path[:0]=[str(BASE),str(DIP)]
import first_combined
import numpy as np
from maze.interface import Move
from maze.grid import destination,wave,locations
MOVES=tuple(Move);VECTORS=tuple(m.value for m in MOVES);BACK=tuple(VECTORS.index((-x,-y)) for x,y in VECTORS)
INITIAL=[.20,.12,.22,.12,.06,.12,.04,.04]
@lru_cache(1)
def solver():return first_combined.load((BASE/'selection.json').read_bytes()).solver
@lru_cache(8192)
def baseline(v,h):return solver().scores(v,h)
def fallback(memory,goal):
    h,w=len(memory),len(memory[0]);arr=np.full((2,3,h,w),30000,np.int16)
    for k,grid in enumerate((tuple(r.replace('?','.') for r in memory),memory)):
        for i,points in enumerate((locations(grid,'F'),locations(grid,'R'),[goal])):
            for (x,y),distance,_ in wave(grid,[p for p in points if grid[p[1]][p[0]] not in '#?']):arr[k,i,y,x]=distance
    return arr
@lru_cache(1)
def native():
    try:lib=ctypes.CDLL(str(HERE/'public_distances.dll'))
    except OSError:return None
    f=lib.distances;f.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];f.restype=None
    return f
@lru_cache(512)
def routes(memory,goal):
    h,w=len(memory),len(memory[0]);f=native()
    if f is None:return fallback(memory,goal)
    out=np.empty((2,3,h,w),np.int16);f(''.join(memory).encode('ascii'),w,h,goal[1]*w+goal[0],out.ctypes.data);return out
@lru_cache(8192)
def features(v,pair):
    q=baseline(v,pair);own=int(q.argmax());valid=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    plausible=valid&(q>=q[own]-16)
    if not plausible[own] or plausible.sum()<2:return q,None
    unit=min(4.,max(.40,float(np.std(q[plausible]))))
    px,py=v.position;ds=routes(v.memory,(px+v.dx,py+v.dy));h,w=ds.shape[-2:];df=v.fuel_distance;dr=v.repair_distance
    lowF=v.fuel-(df if df is not None else v.fuel);lowR=2*v.health-1-(dr if dr is not None else 2*v.health-1)
    uf=max(0.,min(1.,(26-lowF)/30));ur=max(0.,min(1.,(26-lowR)/30))
    mix=max(.08,min(.92,.5+(lowR-lowF)/32));safe=ds[1,2,py,px]<=min(v.fuel,2*v.health-1)
    service=.20 if safe else 1.;step=v.last_move.value if v.moved else (0,0);inverse=BACK[MOVES.index(v.last_move)] if v.moved else -1
    phi=np.zeros((8,8),np.float64)
    for a,(dx,dy) in enumerate(VECTORS):
        if not plausible[a]:continue
        xx,yy=px+dx,py+dy
        change=(ds[:,:,py,px]-ds[:,:,yy,xx]).clip(-1,1).astype(float)
        if a==inverse:
            if df is not None and pair[0] is not None:change[0,0]=df-pair[0]
            if dr is not None and pair[1] is not None:change[0,1]=dr-pair[1]
        of,orr,og=change[0];cf,cr,cg=change[1]
        frontier=sum(r[max(0,xx-1):min(w,xx+2)].count('?') for r in v.memory[max(0,yy-1):min(h,yy+2)])/5
        phi[a]=[service*uf*of,service*ur*orr,service*(mix*of+(1-mix)*orr),service*(mix*cf+(1-mix)*cr),og,cg,service*frontier,(dx*step[0]+dy*step[1])/2]
    phi-=phi[own];phi[~plausible]=0.
    return q,phi*unit
def scored(v,h,theta):
    if not np.any(theta):return baseline(v,h)
    q,phi=features(v,h)
    return q if phi is None else batch(q,phi,theta[None])[0]
def batch(q,phi,theta):
    # The same left-to-right reduction is used by a fresh controller and grouped rollouts.
    return q+np.sum(theta[:,None,:]*phi[None,:,:],axis=2,dtype=np.float64)
class Controller:
    def __init__(self,theta):self.theta=np.array(theta,np.float64);self.previous=(None,None)
    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        return scored(v,h,self.theta)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]
def load(weights):
    t=json.loads(weights)['theta'];assert len(t)==8 and np.isfinite(t).all()
    return Controller(t)
