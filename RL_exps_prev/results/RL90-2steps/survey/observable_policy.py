"""Choose an early move by how many compatible hypotheses can retain an observable route."""
from functools import lru_cache
import numpy as np
from composed import late_scores
from global_atlas import parent
from observable_lookahead import sample
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)


def options():
    return [(0,0,0.)]+[(depth,gap,margin) for depth in (1,4,8) for gap in (2,12) for margin in (.20,.5)]


@lru_cache(1024)
def fields(v,pair):
    w=len(v.memory[0]);p=v.position[1]*w+v.position[0]
    dx,dy=v.last_move.value if v.moved else (0,0)
    return sample("".join(v.memory).encode(),w,len(v.memory),p,p-dx-w*dy,p+v.dx+w*v.dy,
                  v.fuel_distance,v.repair_distance,*(-1 if g is None else g for g in pair),v.fuel,v.health)


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None
    depth,gap,margin=params
    if not depth or min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>gap:return q,late
    legal=np.asarray([destination(v.window,(1,1),m) is not None for m in MOVES])
    own=int(q.argmax())
    if legal.sum()<2 or not legal[own]:return q,late
    values,stats=fields(v,pair);voted=values[(1,4,8).index(depth)]
    if stats[2]<2 or voted[legal].max()-voted[own]<2*stats[2]*margin:return q,late
    return np.where(legal & (voted==voted[legal].max()),q,-1.e12),late
