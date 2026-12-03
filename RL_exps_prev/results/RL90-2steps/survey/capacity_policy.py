"""Choose physical moves using viable full service chains on hypothetical unseen road layouts."""
from functools import lru_cache
import numpy as np
from capacity_worlds import estimates,ratings
from composed import late_scores
from global_atlas import parent
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)

def options():
    return [(0,0,0.,0)]+[(mode,gap,margin,support) for mode in (1,2) for gap in (2,12)
                         for margin,support in ((.15,2),(.4,4),(.66,8))]

@lru_cache(1024)
def fields(v,pair):
    votes,_=estimates(v,pair)
    return ratings(votes),votes[0,0]

def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    mode,gap,margin,support=params
    if not mode or min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>gap:return q,late
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
    own=int(q.argmax())
    if legal.sum()<2 or not legal[own]:return q,late
    predictions,n=fields(v,pair)
    score=predictions[mode-1];best=score[legal].max()
    if n<support or best-score[own]<margin:return q,late
    return np.where(legal & (score>=best-.025),q,-1.e12),late
