"""An observable choice between the stock W9 action and the inverse of the executed last move."""
from functools import lru_cache
from pathlib import Path
import json,os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
BASE=DIP/'results/RL90-2steps/wave9';sys.path[:0]=[str(BASE),str(DIP)]
import first_combined
import numpy as np
from maze.interface import Move
from maze.grid import destination,wave
MOVES=tuple(Move);VECTORS=tuple(m.value for m in MOVES);BACK=tuple(VECTORS.index((-x,-y)) for x,y in VECTORS)
@lru_cache(1)
def stock_solver():return first_combined.load((BASE/'selection.json').read_bytes()).solver
@lru_cache(8192)
def baseline(v,prev):return stock_solver().scores(v,prev)
def event(v,h):
    if not v.moved or v.last_move is None or h[0] is None or h[1] is None:return None
    if v.fuel_distance is None or v.repair_distance is None or v.fuel_distance-h[0]!=1:return None
    a=BACK[MOVES.index(v.last_move)]
    if destination(v.window,(1,1),MOVES[a]) is None:return None
    return ('joint' if v.repair_distance-h[1]==1 else 'fuel-only'),a
def low_stock(v):
    return min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<=3 and max(abs(v.dx),abs(v.dy))>min(v.fuel,2*v.health-1)
@lru_cache(128)
def known_goals(memory,goal):
    g=tuple(row.replace('?','#') for row in memory)
    gx,gy=goal
    if g[gy][gx]=='#':return {}
    return {p:d for p,d,_ in wave(g,[goal])}
def features(v,h,back,own,q):
    f=v.fuel;r=2*v.health-1;df=v.fuel_distance;dr=v.repair_distance
    px,py=v.position;goal=(px+v.dx,py+v.dy);bg=known_goals(v.memory,goal)
    dx,dy=VECTORS[back];ox,oy=VECTORS[own];cur=max(abs(v.dx),abs(v.dy))
    fg=f-df;rg=r-dr;d0=bg.get((px,py),999);da=bg.get((px+dx,py+dy),999);dw=bg.get((px+ox,py+oy),999)
    valid=sum(destination(v.window,(1,1),m) is not None for m in MOVES)
    margin=float(q[own])-float(q[back]);maximum=max(abs(v.dx),abs(v.dy),1)
    current=[f/50,r/80,df/20,dr/20,fg/20,rg/35,min(fg,rg)/15,(fg-rg)/30,
             fg<=0,fg<=3,fg<=7,rg<=0,rg<=3,rg<=7,min(f,r)/30,abs(fg-rg)/30,
             cur/40,(min(f,r)-cur)/25,cur==1,valid/8,(v.repair_distance-h[1]),dx*ox+dy*oy,
             (dx*v.dx+dy*v.dy)/maximum,(ox*v.dx+oy*v.dy)/maximum,
             cur-max(abs(v.dx-dx),abs(v.dy-dy)),cur-max(abs(v.dx-ox),abs(v.dy-oy)),
             min(14.,np.log1p(max(0,margin))),margin<.5,margin>5,margin>50,
             d0<999,min(d0,80)/40,d0<=min(f,r),np.clip(dw-da,-5,5),da<=min(f,r)-1,dw<=min(f,r)-1,
             v.window[1+dy][1+dx]=='F',v.window[1+dy][1+dx]=='R',v.window[1+oy][1+ox]=='F',v.window[1+oy][1+ox]=='R',
             low_stock(v),v.fuel_distance<=3,v.repair_distance<=3,v.health==100,v.fuel==100]
    return np.array(current,np.float32)
def probabilities(x,config):
    xx=((x-np.asarray(config['mean']))/np.asarray(config['sd'])).clip(-5,5);out=[]
    for head in config['models']:
        z=xx@np.asarray(head['weight'])+np.asarray(head['bias']);p=np.exp(z-z.max());out.append(p/p.sum())
    return np.mean(out,axis=0)
def act(v,h,q,method,config=None):
    own=int(q.argmax());item=event(v,h)
    if method=='W9' or item is None:return own
    kind,a=item
    if a==own:return own
    if method=='any-F' or method==kind:return a
    if kind!='joint':return own
    if method=='low-stock':return a if low_stock(v) else own
    if method=='learned':
        x=features(v,h,a,own,q);p=probabilities(x,config);cost,fee=config['gate']
        if p[2]-cost*p[0]>fee:return a
    return own
class Controller:
    def __init__(self,cfg):self.cfg=cfg;self.previous=(None,None)
    def choose(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        return MOVES[act(v,h,baseline(v,h),self.cfg['method'],self.cfg)]
    def scores(self,v):
        move=self.choose(v);q=np.zeros(8,np.float32);q[MOVES.index(move)]=1.;return q
def load(weights):return Controller(json.loads(weights))
