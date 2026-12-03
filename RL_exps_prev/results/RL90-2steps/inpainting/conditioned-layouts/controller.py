"""Full-chain decision readout of exactly consistent proposed unseen maps."""
from functools import lru_cache
import numpy as np
try:
    from .common import HERE,MOVES,legal,q9,read
    from .worlds import infer,rates
    from .readout import field,comparison
except ImportError:
    from common import HERE,MOVES,legal,q9,read
    from worlds import infer,rates
    from readout import field,comparison

# scope / maximum visible ordinary cells / required accepted worlds / native or robustness gap
CONFIG={
    "native-hard":("early",20,3,"hard",.45,.10),
    "start-time":("start",0,3,"time",.40,.18),
    "start-consensus":("start",0,5,"time",.65,.35),
    "early-time":("early",20,4,"time",.50,.24),
    "early-consensus":("early",26,5,"time",.72,.43),
    "start-returns":("start",0,2,"learned",0.,.035),
    "early-returns":("early",20,3,"learned",0.,.075),
    "early-cautious":("early",26,4,"learned",0.,.16),
}

class Controller:
    def __init__(self,mode=None,budget=None):
        self.mode=mode;self.budget=budget or read(HERE/"fit-freeze.json")["budget"];self.previous=(None,None)
        f=read(HERE/"return-head.json");self.center=np.array(f["center"]);self.scale=np.array(f["scale"]);self.weights=np.array(f["weights"])

    @lru_cache(maxsize=160)
    def estimate(self,v,old,family):
        votes,grad,stats,_=infer(v,old,family,self.budget)
        return field(votes,grad,stats),stats,float(votes[0,0])

    def decisions(self,v,old,baseline,modes):
        own=int(np.argmax(baseline));out=dict.fromkeys(modes,own)
        if max(v.fuel,v.health)>=95 or len(legal(v))<2:return out
        seen=sum(len(row)-sum(row.count(c) for c in "?FR") for row in v.memory)
        if v.last_move is not None and seen>26:return out
        if v.fuel_distance is None or v.repair_distance is None:return out
        if min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>11:return out
        allowed=legal(v)
        for mode in modes:
            if mode=="wave9":continue
            family,gate=mode.split("/")
            scope,n,minworld,rule,minimum,gap=CONFIG[gate]
            if (scope=="start" and v.last_move is not None) or (scope=="early" and seen>n):continue
            fields,stats,votes=self.estimate(v,tuple(old),family)
            if stats[6]<minworld or votes<minworld:continue
            native,robust,opt,soft=fields[:4]
            if rule=="hard":
                a=max(allowed,key=lambda x:(robust[x],native[x],baseline[x],-x))
                if native[a]-native[own]>=minimum and robust[a]-robust[own]>=gap:out[mode]=a
            elif rule=="time":
                preference=.50*opt+.35*soft+.15*robust
                a=max(allowed,key=lambda x:(preference[x],native[x],baseline[x],-x))
                if native[a]>=native[own]-.04 and opt[a]>=minimum and preference[a]-preference[own]>=gap:out[mode]=a
            else:
                def gain(a):
                    if a==own:return 0.
                    x=comparison(v,baseline,fields,stats,own,a)
                    return float(((x-self.center)/self.scale)@self.weights)
                gains={a:gain(a) for a in allowed};a=max(allowed,key=lambda x:(gains[x],baseline[x],-x))
                if gains[a]>=gap and native[a]>=native[own]-.10:out[mode]=a
        return out

    def scores(self,view,previous=None):
        if previous is None:
            previous=self.previous if view.last_move is not None else (None,None)
            self.previous=(view.fuel_distance,view.repair_distance)
        elif view.last_move is None:previous=(None,None)
        q=np.asarray(q9(view,previous),dtype=float).copy();a=self.decisions(view,previous,q,[self.mode])[self.mode]
        if a!=int(np.argmax(q)):q[a]=np.max(q)+1
        return q

    def choose(self,view):return MOVES[int(np.argmax(self.scores(view)))]

def load(mode=None):return Controller(mode or read(HERE/"freeze.json")["primary"])
