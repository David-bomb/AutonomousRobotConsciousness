"""Gate the original capacity action against W9, using the fixed 0.10 full-path score."""
from functools import lru_cache
import numpy as np
try:
    from .pair_common import MOVES,q9,capacity,history,evidence
except ImportError:
    from pair_common import MOVES,q9,capacity,history,evidence

MODES=("wave9","raw","scan","policy")
THRESHOLD=.10

@lru_cache(2048)
def original(v,old,own):return capacity.candidate(v,tuple(old),own)

@lru_cache(1024)
def applicable(v,old):
    if not evidence.eligible(v,old) or max(v.fuel,v.health)>=84:return False
    foot=history.Footprint(v)
    if v.position not in foot.cells:return False
    minimum=max(1,(foot.target.bit_count()-9+4)//5)
    return any(foot.unrestricted(p,t) for p in foot.cells for t in range(minimum,7) if
               max(v.fuel+t,v.health+t//2)<84 and max(abs(p[0]-v.position[0]),abs(p[1]-v.position[1]))<=t)

@lru_cache(128)
def assess(v,old,own):
    if not applicable(v,old):return None
    proposal=original(v,old,own)
    if proposal is None:return None
    alt,margin,_=proposal;alt=int(alt)
    if alt==own:return None
    sample=evidence.estimate(v,old);modes={}
    for mode in MODES[1:]:
        score,n,ph=evidence.summary(sample,mode);value=.5*score[1]+.3*score[2]+.2*score[0]
        delta=float(value[alt]-value[own])
        modes[mode]=dict(worlds=n,phases=ph,own=float(value[own]),alternative=float(value[alt]),delta=delta,
                         selected=alt if n>=1 and delta>THRESHOLD else own)
    return dict(own=own,alternative=alt,proposal_margin=margin,fields=modes,evidence=sample)

class Controller:
    def __init__(self,mode="policy"):
        assert mode in MODES;self.mode=mode;self.previous=(None,None)

    def scores(self,view,previous=None):
        if previous is None:
            previous=self.previous if view.last_move is not None else (None,None)
            self.previous=(view.fuel_distance,view.repair_distance)
        elif view.last_move is None:previous=(None,None)
        q=np.asarray(q9(view,previous),float).copy();own=int(q.argmax())
        if self.mode=="wave9":return q
        result=assess(view,tuple(previous),own)
        if result is not None:
            a=result["fields"][self.mode]["selected"]
            if a!=own:q[a]=max(q)+1.
        return q
    def choose(self,view):return MOVES[int(np.argmax(self.scores(view)))]

def load(serialized=None):return Controller()
