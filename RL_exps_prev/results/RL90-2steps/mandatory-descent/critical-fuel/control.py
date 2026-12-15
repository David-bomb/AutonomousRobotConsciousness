from functools import lru_cache
import json
import numpy as np
try:
    from .common import HERE,base,read,MOVES
    from .domain import allowed_state,core,exact,best,order,layouts,station_mask
    from .features import build
    from .learner import prediction
except ImportError:
    from common import HERE,base,read,MOVES
    from domain import allowed_state,core,exact,best,order,layouts,station_mask
    from features import build
    from learner import prediction
def terminal_x(v,old,p,a,own):
    x,gp,mask,leg,rev,q,_,n=build(v,old);raw,w,h,pos,prev,goal,df,dr,*_=layouts.evidence(v,old);bb=order.board(raw,w,h,goal)
    masks=[station_mask(bb,pos,pos+dx+dy*w,prev,(df,dr),old,v.fuel,v.health) if leg[i] else 0 for i,(dx,dy) in enumerate(k.value for k in MOVES)]
    union=int(np.bitwise_or.reduce(masks));named=union.bit_count()==1;alignment=0
    if named:
        site=bb[2][0][union.bit_length()-1][0];tx,ty=site%w-pos%w,site//w-pos//w;dx,dy=MOVES[a].value;alignment=(dx*tx+dy*ty)/max(1,abs(tx),abs(ty))
    return np.array([v.fuel,v.health,df,dr,v.fuel-df,np.clip(2*v.health-1-2*df-dr,-30,50),dr<=3,0 if old[0] is None else old[0]-df,
        0 if old[1] is None else old[1]-dr,p[a],p[own],p[a]-p[own],gp[a]-gp[own],n/12,named,alignment,a==rev,own==rev],float)
def ridge(x,y,weight):
    x=np.array(x);y=np.array(y);w=np.array(weight);mu=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));sd[sd<1e-6]=1
    z=np.column_stack((np.ones(len(y)),np.clip((x-mu)/sd,-6,6)));reg=np.diag([0]+[5]*x.shape[1])
    b=np.linalg.solve((z.T*w)@z+reg,(z.T*w)@y)
    return dict(mean=mu.tolist(),sd=sd.tolist(),b=b.tolist())
def risk(x,h):
    return float(np.clip((x-h["mean"])/h["sd"],-6,6)@np.asarray(h["b"][1:])+h["b"][0])
def action(v,old,p,threshold,gate=None):
    gp,mask,leg,rev,q,*_=core(v,old);own=int(q.argmax());a=best(q,p,mask)
    if a==own or not (p[a]>=.60 and p[a]-p[own]>threshold):return own
    if gate is not None and risk(terminal_x(v,old,p,a,own),gate)<=0:return own
    return a
class Public:
    def __init__(self,params,mode="main",threshold=None):
        self.params=params;self.mode=mode;self.previous=(None,None);self.threshold=params["threshold"] if threshold is None else threshold
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None)
            self.previous=(v.fuel_distance,v.repair_distance)
        if v.last_move is None:previous=(None,None)
        old=tuple(previous);q=np.asarray(base.q9(v,old),float).copy()
        if self.mode=="w9" or not allowed_state(v,old):return q
        gp,_,_,rev,*_=core(v,old)
        p=exact(v,old,gp,rev) if self.mode=="grammar" else prediction(v,old,self.params["heads"]["native" if self.mode=="native" else "full"])
        a=action(v,old,p,self.threshold,self.params.get("terminal_head") if self.mode=="main" else None)
        if a!=int(q.argmax()):q[a]=q.max()+1
        return q
    def choose(self,v):return MOVES[int(np.argmax(self.scores(v)))]
def load(serialized=None):
    obj=json.loads(serialized) if serialized else read(HERE/"choice.json");return Public(obj)
