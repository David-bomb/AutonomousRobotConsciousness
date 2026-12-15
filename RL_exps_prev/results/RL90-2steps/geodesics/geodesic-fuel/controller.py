from functools import lru_cache
from pathlib import Path
import json,numpy as np
if __package__:
    from .common import HERE,MOVES,safe_gate,q9
    from .features import evidence,features,stations
    from .ranking import predict
    from .search import params,cached_joint
else:
    from common import HERE,MOVES,safe_gate,q9
    from features import evidence,features,stations
    from ranking import predict
    from search import params,cached_joint

# The configuration specifies a support set, largest fuel slack, and optional learned advantage.
CONFIG={'walk-0':('walk',0,None),'walk-3':('walk',3,None),'walk-5':('walk',5,None),
    'simple-0':('simple',0,None),'simple-3':('simple',3,None),'simple-5':('simple',5,None),
    'joint-0':('joint',0,None),'joint-3':('joint',3,None),'joint-5':('joint',5,None),
    'safe-01':('safe',1,None),'safe-rank-01':('safe',1,.15),
    'walk-rank-0':('walk',0,.16),'walk-rank-3':('walk',3,.16),'walk-rank-5':('walk',5,.28),
    'joint-rank-0':('joint',0,.16),'joint-rank-3':('joint',3,.16),'joint-rank-5':('joint',5,.28),
    'joint-wide-3':('joint',3,.04),'joint-cautious-3':('joint',3,.34),
    'terminal-rank-0':('terminal',0,.16),'terminal-rank-3':('terminal',3,.16),'terminal-rank-5':('terminal',5,.28)}

def equal_possible(v,pair,a):
    # Only called after downhill is ruled out and f=dF+1. The old previous readings are relaxed.
    mem,w,h,pos,prev,goal,df,dr,_,_=params(v,pair);ax,ay=MOVES[a].value;n=pos+ax+w*ay
    observation=(mem,w,h,n,pos,goal,df,-1,df,dr)
    out,_,_=cached_joint(observation,600,1)
    return np.any(out[:,0]!=0)

class Controller:
    def __init__(self,weights,mode):
        self.weights=weights;self.mode=mode;self.reset()
    def reset(self):self.previous=None,None
    def decisions(self,v,pair,q,modes):
        own=int(q.argmax());ans={m:own for m in modes}
        if not safe_gate(v,5) or v.repair_distance is None:return ans
        if any(len(z)!=2 for z in stations(v.memory).values()):return ans
        slack=v.fuel-v.fuel_distance
        active=[m for m in modes if m!='wave9' and slack<=CONFIG[m][1]]
        if not active:return ans
        e=evidence(v,pair);opts={'walk':e[5],'simple':e[6],'joint':e[7],'safe':e[7],'terminal':e[7]};rank={};cache={};equal=None
        for mode in active:
            family,_,margin=CONFIG[mode];choices=opts[family]
            if not choices:continue
            if family=='safe':
                if own in choices:continue
                if slack==1:
                    if equal is None:equal=equal_possible(v,pair,own)
                    if equal:continue
            if margin is None or len(choices)==1:
                if own not in choices:ans[mode]=max(choices,key=lambda a:q[a])
                continue
            key=family if family in ('walk','terminal') else 'joint'
            if key not in rank:
                if not cache:cache=features(v,pair,q,e)
                rank[key]={a:float(predict(b if key=='walk' else b+x,self.weights[key])) for a,(b,x) in cache.items()}
                if key=='terminal':
                    for a,(b,x) in cache.items():rank[key][a]=.55*predict(b+x,self.weights['joint'])+.45*rank[key][a]
            best=max(choices,key=lambda a:(rank[key][a],q[a],-a))
            if own not in choices or rank[key][best]-rank[key][own]>=margin:ans[mode]=best
        return ans
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None);self.previous=v.fuel_distance,v.repair_distance
        q=q9(v,previous);a=self.decisions(v,previous,q,[self.mode])[self.mode];old=int(q.argmax())
        if a==old:return q
        out=q.copy();out[a]=out[old]+max(1.,abs(out[old])*.01);return out
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]

def load(weights=None,mode=None):
    if weights is None:weights=(HERE/'weights.json').read_bytes()
    if isinstance(weights,str) and not weights.lstrip().startswith('{'):weights=Path(weights)
    if isinstance(weights,Path):weights=weights.read_bytes()
    if isinstance(weights,(bytes,str)):weights=json.loads(weights)
    if mode is None:mode=json.loads((HERE/'freeze.json').read_bytes())['winner']
    if mode not in CONFIG:raise ValueError(mode)
    return Controller(weights,mode)
