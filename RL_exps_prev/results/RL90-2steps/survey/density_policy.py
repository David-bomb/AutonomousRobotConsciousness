"""Physical decisions from identical proposed maps with uniform or learned density weights."""
import numpy as np
from composed import late_scores
from global_atlas import parent
from layout_weights import votes
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)


def options():
    return [(0,0.)]+[(m,gap) for m in (1,2,3,4) for gap in (.15,.35,.60)]


def scores(v,pair,params):
    q=parent().adjust(v,pair);late=late_scores(v,pair,1) is not None;mode,gap=params
    if not mode or min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>12:return q,late
    legal=np.asarray([destination(v.window,(1,1),m) is not None for m in MOVES]);own=int(q.argmax())
    if legal.sum()<2 or not legal[own]:return q,late
    matrix,n=votes(v,pair)
    if n<2:return q,late
    value=matrix[min(2,mode-1)];best=value[legal].max()
    if best-value[own]<gap:return q,late
    mask=legal & (value>=best-.025)
    if mode==4:
        mask &= matrix[0]>=matrix[0,legal].max()-.025
        if not mask.any():return q,late
    return np.where(mask,q,-1.e12),late
