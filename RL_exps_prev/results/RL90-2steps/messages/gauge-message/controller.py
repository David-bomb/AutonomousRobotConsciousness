"""Deployable scorer using the observed board and previous two sensor values."""
from functools import lru_cache
import numpy as np
try:
    from .common import HERE,MOVES,base,legal,q9,read
    from .features import fused,public_features
    from .graph import args,masses,signals
except ImportError:
    from common import HERE,MOVES,base,legal,q9,read
    from features import fused,public_features
    from graph import args,masses,signals

# Maximum excess steps to nearest service, scope, minimum score advantage, minimum probability.
CONFIG={
    "proof":(0,"proof",0.,0.),
    "fuel0":(0,"fuel",.22,.56),
    "both0":(0,"both",.23,.59),
    "both2":(2,"both",.29,.64),
    "both4":(4,"both",.39,.70),
    "strong8":(8,"both",.64,.80),
    "opening":(10,"opening",.40,.74),
}

def physical_targets(v):
    if len(legal(v))<2:return ()
    data=[]
    for j,(d,stock) in enumerate(((v.fuel_distance,v.fuel),(v.repair_distance,2*v.health))):
        if d is None or not 1<=d<=32 or not 0<=stock-d<=11:continue
        if max(abs(v.dx),abs(v.dy))<=stock:
            x,y=v.position
            if base.public_goal_bound(v.memory,(x,y),(x+v.dx,y+v.dy))<=stock:continue
        data.append((stock-d,j))
    return tuple(sorted(data))

def probabilities(parameters, family, public, edge):
    x=fused(public,edge)
    for l in (0,2,4):
        x=x@parameters[f"{family}_{l}w"].T+parameters[f"{family}_{l}b"]
        if l!=4:x=np.maximum(x,0)
    x=np.exp(x-x.max(axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)

class Controller:
    def __init__(self,mode=None):
        self.mode=mode
        self.theta=np.asarray(read(HERE/"edges.json")["theta"])
        with np.load(HERE/"weights.npz") as f:self.params={name:f[name] for name in f.files}
        self.previous=(None,None)

    def forecast(self,v,old,families):
        public=public_features(v,old);param=args(v,old);out={}
        for family in families:
            raw=(np.ones((2,8)) if family=="disconnected" else masses(param,self.theta if family=="connected" else np.zeros(7)))
            info=np.zeros((2,8,5),np.float32) if family=="disconnected" else signals(raw)
            p=probabilities(self.params,family,public,info)
            # Reverse is a measured previous location. The same deterministic evidence is supplied to all heads.
            if v.last_move is not None and v.moved and all(d is not None for d in old):
                reverse=(2,3,0,1,6,7,4,5)[MOVES.index(v.last_move)]
                for j,d in enumerate((v.fuel_distance,v.repair_distance)):
                    if d is not None:
                        p[j,reverse]=0;p[j,reverse,int(d-old[j])+1]=1
            out[family]=(p,raw)
        return out

    def decisions(self,v,old,baseline,modes):
        own=int(np.argmax(baseline));out=dict.fromkeys(modes,own);targets=physical_targets(v)
        if not targets:return out
        remaining={};actions=legal(v)
        for name in modes:
            if name=="wave9":continue
            family,mode=name.split("/",1);slack,scope,margin,minimum=CONFIG[mode]
            relevant=[(s,j) for s,j in targets if s<=slack and (scope!="fuel" or j==0)]
            if scope=="opening" and (max(v.fuel,v.health)>=95 or sum(len(row)-row.count("?") for row in v.memory)>40):continue
            if relevant:remaining[name]=(family,mode,relevant[0],margin,minimum)
        if not remaining:return out
        predictions=self.forecast(v,old,{r[0] for r in remaining.values()})
        for name,(family,mode,(s,j),margin,minimum) in remaining.items():
            p,raw=predictions[family]
            if mode=="proof" and (raw[j,own]>0 or not np.any(raw[j]>0)):continue
            utility=p[j,:,2]-(.05 if s==0 else .30)*p[j,:,0]
            allowed=[a for a in actions if mode!="proof" or raw[j,a]>0]
            if not allowed:continue
            a=max(allowed,key=lambda a:(utility[a],float(baseline[a]),-a))
            if mode=="proof" or (utility[a]-utility[own]>=margin and p[j,a,2]>=minimum):out[name]=a
        return out

    def scores(self,view,previous=None):
        if previous is None:
            previous=self.previous if view.last_move is not None else (None,None)
            self.previous=(view.fuel_distance,view.repair_distance)
        elif view.last_move is None:previous=(None,None)
        q=np.asarray(q9(view,previous),dtype=float).copy()
        a=self.decisions(view,previous,q,[self.mode])[self.mode]
        if a!=int(np.argmax(q)):q[a]=np.max(q)+1
        return q

    def choose(self,view):
        return MOVES[int(np.argmax(self.scores(view)))]

def load(mode=None):
    return Controller(mode or read(HERE/"freeze.json")["primary"])
