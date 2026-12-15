from functools import lru_cache
import json
import numpy as np
try:from .common import HERE,base,w9,proposal,eligible,MOVES,read
except ImportError:from common import HERE,base,w9,proposal,eligible,MOVES,read
FEATURES=("fuel","health","dF","dR","fuel_slack","repair_slack","repair_via_F","safe_via_F","repair_nearer","previous_F","previous_R",
          "grammar_advantage","goal_chebyshev","visible_F","visible_R","legal_count","urgent_1","urgent_3","near_R","tight_R","approaching_F")
REPAIR={"health","dR","repair_slack","repair_via_F","safe_via_F","repair_nearer","previous_R","visible_R","near_R","tight_R"}
def features(v,old):
    d,r=v.fuel_distance,v.repair_distance;f,h=v.fuel,v.health;gap=proposal(v,old)[1]
    slack=f-d;repair=2*h-1-r;bridge=repair-2*d;prior=old[0]-d
    return np.array([f,h,d,r,np.clip(slack,-10,20),np.clip(repair,-30,60),np.clip(bridge,-30,50),bridge>=0,
        r<d,prior,old[1]-r,gap,max(abs(v.dx),abs(v.dy)),any("F" in row for row in v.memory),any("R" in row for row in v.memory),
        len(base.legal(v)),slack<=1,slack<=3,r<=3,repair<=8,prior>0],float)
def fit(rows,kind):
    ix=[i for i,n in enumerate(FEATURES) if kind!="no_repair" or n not in REPAIR]
    x=np.array([r["x"] for r in rows])[:,ix];y=np.array([r["y"] for r in rows]);weights=np.array([r["weight"] for r in rows])
    mean=np.average(x,axis=0,weights=weights);sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=weights));sd[sd<1e-7]=1
    z=np.column_stack((np.ones(len(y)),np.clip((x-mean)/sd,-6,6)));ridge=np.diag([0]+[4]*len(ix))
    c=np.linalg.solve((z.T*weights)@z+ridge,(z.T*weights)@y)
    return dict(ix=ix,mean=mean.tolist(),sd=sd.tolist(),coef=c.tolist())
def value(x,head):
    z=np.clip((x[head["ix"]]-head["mean"])/head["sd"],-6,6);return float(z@np.asarray(head["coef"][1:])+head["coef"][0])
@lru_cache(4096)
def data(v,old):
    own=w9(v,old)
    if not eligible(v,old,6):return own,own,None
    alt,_,has=proposal(v,old)
    if not has or alt==own:return own,own,None
    return own,alt,features(v,old)
def decide(v,old,head,th):
    own,alt,x=data(v,old);return alt if x is not None and value(x,head)>th else own
class Controller:
    def __init__(self,head,threshold):
        self.head=head;self.threshold=threshold;self.previous=(None,None)
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None)
            self.previous=(v.fuel_distance,v.repair_distance)
        if v.last_move is None:previous=(None,None)
        q=np.asarray(base.q9(v,previous),float).copy();a=decide(v,tuple(previous),self.head,self.threshold)
        if a!=int(q.argmax()):q[a]=float(q.max())+1
        return q
    def choose(self,v):return MOVES[int(np.argmax(self.scores(v)))]
def load(serialized=None):
    z=json.loads(serialized) if serialized else read(HERE/"choice.json")
    return Controller(z["heads"]["all"],z["threshold"])
