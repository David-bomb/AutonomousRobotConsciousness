"""All history inference is computed anew from the public observation and the prior F/R pair."""
from functools import lru_cache
import numpy as np
try:
    from .common import HERE,MOVES,legal,q9,read
    from .history import Footprint
    from .evidence import MODES,eligible,estimate,summary
except ImportError:
    from common import HERE,MOVES,legal,q9,read
    from history import Footprint
    from evidence import MODES,eligible,estimate,summary

# Input support, action rule, minimum lead.
CONFIG={"rescue":(2,"viable",.44),"clock":(3,"clock",.24),"critical":(2,"sensor",.70),
        "returns-light":(1,"return",.035),"returns-mid":(2,"return",.08),"returns-cautious":(3,"return",.16),
        "changed-route":(2,"difference",.19),"consensus":(5,"clock",.46)}

def features(v,base,values,own,a):
    f,n,ph=values;raw=f[:,a]-f[:,own]
    sf=v.fuel-v.fuel_distance;sr=2*v.health-v.repair_distance
    target=3 if sf<=sr else 4
    qdiff=np.tanh(min(50.,max(0.,base[own]-base[a]))/6)
    conf=min(1.,np.log1p(n)/3);count=sum(len(s)-sum(s.count(c) for c in "?FR") for s in v.memory)
    return np.array([1.,*raw,f[0,a],f[0,own],f[1,a],f[1,own],raw[target],conf,raw[0]*conf,raw[1]*conf,
                     raw[target]*conf,qdiff,np.clip(sf/10,-1,2),np.clip(sr/16,-1,2),np.tanh((2*v.health-v.fuel)/25),
                     min(1.,count/39),raw[target]*int(min(sf,sr)<=2),raw[0]*qdiff,raw[1]*qdiff,ph/max(n,1)-1])

def choose(v,base,mode,gate,data,model):
    own=int(np.argmax(base));allowed=legal(v);f,n,ph=data[mode];minimum,rule,threshold=CONFIG[gate]
    if n<minimum:return own
    viable,opt,soft,gf,gr=f;sf=v.fuel-v.fuel_distance;sr=2*v.health-v.repair_distance
    if rule=="return":
        center,scale,weight=model;score={a:0. if a==own else float((features(v,base,(f,n,ph),own,a)-center)/scale@weight) for a in allowed}
        a=max(allowed,key=lambda j:(score[j],base[j],-j))
        return a if score[a]>=threshold and viable[a]>=viable[own]-.15 else own
    time=.5*opt+.30*soft+.2*viable
    if rule=="viable":score=.8*viable+.20*soft
    elif rule=="sensor":
        if min(sf,sr)>3 or abs(sf-sr)<2:return own
        score=.8*(gf if sf<sr else gr)+.2*time
    else:score=time
    a=max(allowed,key=lambda j:(score[j],base[j],-j))
    if rule=="difference":
        r=data["raw"][0];rscore=.5*r[1]+.30*r[2]+.2*r[0]
        if score[a]-score[own]-(rscore[a]-rscore[own])<.2:return own
    return a if score[a]-score[own]>=threshold and viable[a]>=viable[own]-.1 else own

class Controller:
    def __init__(self,mode=None):
        self.mode=mode or read(HERE/"freeze.json")["primary"]
        weights=read(HERE/"return-head.json");self.model=tuple(np.asarray(weights[k]) for k in ("center","scale","weights"))
        self.previous=(None,None)

    @lru_cache(512)
    def estimates(self,v,old):
        f=Footprint(v)
        if v.position not in f.cells:return None
        n=f.target.bit_count();minimum=max(1,(n-9+4)//5)
        if not any(f.unrestricted(p,t) for p in f.cells for t in range(minimum,7) if
                   max(v.fuel+t,v.health+t//2)<84 and max(abs(p[0]-v.position[0]),abs(p[1]-v.position[1]))<=t):return None
        result=estimate(v,old);return {m:summary(result,m) for m in MODES}

    def decisions(self,v,old,base,modes):
        own=int(np.argmax(base));ans=dict.fromkeys(modes,own)
        if not eligible(v,old) or max(v.fuel,v.health)>=84:return ans
        fields=self.estimates(v,tuple(old))
        if fields is None:return ans
        for m in modes:
            if m=="wave9":continue
            family,gate=m.split("/");ans[m]=choose(v,base,family,gate,fields,self.model)
        return ans

    def scores(self,view,previous=None):
        if previous is None:
            previous=self.previous if view.last_move is not None else (None,None)
            self.previous=(view.fuel_distance,view.repair_distance)
        elif view.last_move is None:previous=(None,None)
        q=np.asarray(q9(view,previous),float).copy()
        a=self.decisions(view,previous,q,[self.mode])[self.mode]
        if a!=int(np.argmax(q)):q[a]=max(q)+1.
        return q

    def choose(self,view):return MOVES[int(np.argmax(self.scores(view)))]

def load(serialized=None):return Controller()
