"""First frozen RL90 candidate. All persistent episode information consists of two gauge readings."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from departure_v2 import load as load_departure
from path_model import PathHead
from policy import archive_scores

HERE=Path(__file__).resolve().parent

@lru_cache(1)
def trained():
    return PathHead(HERE/"path-pilot.pt"),load_departure()

class Controller:
    def __init__(self,parameters):
        self.parameters=parameters
        self.previous=(None,None)

    def scores(self,view):
        pair=(None,None) if view.last_move is None else self.previous
        self.previous=(view.fuel_distance,view.repair_distance)
        action_head,departure=trained()
        late=departure.decide(view,pair)
        if late is not None:return late
        mask,own,viable,preference,gradient=action_head.estimate(view,pair)
        limit,bias,gradient_weight,viability_weight,preference_weight,order_weight=self.parameters
        distances=np.array([view.fuel_distance,view.repair_distance],dtype=float)
        stocks=np.array([view.fuel,2*view.health-1],dtype=float)
        slack=stocks-distances
        guarantee=stocks[::-1]-2*distances-distances[::-1]
        priority=-slack/5+order_weight*np.clip(guarantee/8,-3,3)
        priority[distances==0]=-100
        if slack[priority.argmax()]>limit and not order_weight:return archive_scores(view,pair)
        mixture=np.exp(np.clip(priority-priority.max(),-30,0))
        mixture/=mixture.sum()
        expert=np.exp((preference-preference[mask].max()).clip(-20,0))
        score=gradient_weight*(gradient@mixture)+viability_weight*viable+preference_weight*expert
        score[own]+=bias
        return np.where(mask,score,-1.e6)

def load(data):
    return Controller(json.loads(data)["parameters"])
