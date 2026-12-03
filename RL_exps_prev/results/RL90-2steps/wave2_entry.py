"""Frozen period-two action policy, fresh two-register state for every physical trip."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from release_phase import load as load_late
from path_model import PathHead

HERE=Path(__file__).resolve().parent
@lru_cache(1)
def trained():return load_late(),PathHead(HERE/"path-head.pt")

class Controller:
    def __init__(self,spec):
        self.previous=(None,None);self.spec=spec

    def scores(self,view):
        pair=self.previous if view.last_move is not None else (None,None)
        self.previous=(view.fuel_distance,view.repair_distance)
        late,early=trained();q=late.decide(view,pair)
        if q is not None:return q
        if self.spec["method"]=="mission":
            from mission import scores
            return scores(view,pair,self.spec["parameters"])
        mask,own,viable,pref,gradient=early.estimate(view,pair)
        _,bias,gain,risk,expert,order=self.spec["parameters"]
        d=np.array([view.fuel_distance,view.repair_distance],float);stocks=np.array([view.fuel,2*view.health-1],float)
        priority=-(stocks-d)/5+order*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3)
        priority[d==0]=-100
        mix=np.exp((priority-priority.max()).clip(-30,0));mix/=mix.sum()
        q=gain*(gradient@mix)+risk*viable+expert*np.exp((pref-pref[mask].max()).clip(-20,0));q[own]+=bias
        return np.where(mask,q,-1.e6)

def load(weights):return Controller(json.loads(weights))
