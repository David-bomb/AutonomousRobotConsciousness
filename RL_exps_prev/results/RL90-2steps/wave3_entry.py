"""Registered wave-three policy, with two observed service readings retained between moves."""
from functools import lru_cache
import json
from departure_v2 import load as departure

@lru_cache(1)
def late():return departure()

class Policy:
    def __init__(self,args):
        self.previous=(None,None);self.args=args
    def scores(self,v):
        pair=self.previous if v.last_move is not None else (None,None)
        self.previous=(v.fuel_distance,v.repair_distance)
        q=late().decide(v,pair)
        if q is not None:return q
        if self.args["method"]=="risk":
            from risk_model import scores
        elif self.args["method"]=="rescue":
            from rescue_model import scores
        else:
            # The training-side rule excludes the large path head if its common dev is below 85.
            raise ValueError("Unexpected registration")
        return scores(v,pair,self.args["parameters"])

def load(weights):return Policy(json.loads(weights))
