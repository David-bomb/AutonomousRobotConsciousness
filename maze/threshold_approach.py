"""Доли продолжений пути, точно согласованных с длинами, измеренными у станций."""
from functools import lru_cache

import numpy as np

from .cell_hypotheses import occupancy
from .corridor_departure import CorridorGates
from .grid import destination


@lru_cache(maxsize=32)
def opening_ranks(memory, goal):
    board, prior = occupancy(memory)
    height, width = len(memory), len(memory[0])
    rng = np.random.default_rng(42)
    draw = rng.random((48, board.size))
    odds = draw*(1-prior)
    # При пороге 1/2 частота открытия равна оценке по видимой дороге.
    ranks = np.rint(65533 * odds/(odds+(1-draw)*prior)).astype(np.uint16)+1
    ranks[:,board != b"?"] = 0
    ranks[:,board == b"#"] = 65535
    ranks[:,goal[1]*width+goal[0]] = 0
    return np.pad(ranks.reshape(-1,height,width), ((0,0),(1,1),(1,1)), constant_values=65535)


def bounds(ranks, markers, position, distance, prior, previous, neighbors):
    """Минимальный порог, при котором до клетки можно добраться за d ходов."""
    field = np.full_like(ranks, 65535)
    for x,y in markers:
        field[:,y+1,x+1] = 0
    height, width = field.shape[1]-2, field.shape[2]-2
    def shifted(array, dx, dy):
        return array[:,1+dy:1+dy+height,1+dx:1+dx+width]
    corners = [(dx,dy,np.maximum(shifted(ranks,dx,0), shifted(ranks,0,dy)))
               for dx in (-1,1) for dy in (-1,1)]
    records = [(position,distance)]
    if prior is not None and previous is not None:
        records.append((prior,previous))
    count = ranks.shape[0]
    lo = np.zeros(count, dtype=int)
    hi = np.full(count, 65535, dtype=int)
    descents = {}
    for step in range(max(d for _,d in records)+1):
        for (x,y),d in records:
            if step == d:
                lo = np.maximum(lo, field[:,y+1,x+1])
            if step == d-1:
                hi = np.minimum(hi, field[:,y+1,x+1])
        if step == distance-1:
            descents = {m:field[:,y+1,x+1].copy() for m,(x,y) in neighbors.items()}
        next_field = shifted(field,0,0).copy()
        for dx,dy in ((0,-1),(1,0),(0,1),(-1,0)):
            np.minimum(next_field, shifted(field,dx,dy), out=next_field)
        for dx,dy,corner in corners:
            np.minimum(next_field, np.maximum(corner,shifted(field,dx,dy)), out=next_field)
        field[:,1:-1,1:-1] = np.maximum(next_field, shifted(ranks,0,0))
    return lo, hi, descents


@lru_cache(maxsize=64)
def measured_intervals(memory, goal, position, readings, prior, old, sites, moves, ranker):
    ranks = ranker(memory, goal)
    neighbors = {m:destination(memory,position,m) for m in moves}
    return tuple(bounds(ranks, group, position, d, prior, prev, neighbors) if d is not None else None
                 for group,d,prev in zip(sites,readings,old))


class ThresholdApproach(CorridorGates):
    allow_single = False
    ranker = staticmethod(opening_ranks)

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        if not readings[kind] or min(stocks[kind], stocks[1-kind]-1)-readings[kind] >= 2:
            return parent
        goal = view.position[0]+view.dx, view.position[1]+view.dy
        intervals = measured_intervals(view.memory,goal,view.position,readings,prior,old,sites,tuple(options),self.ranker)
        low, high, first = intervals[kind]
        other = intervals[1-kind]
        if other is not None:
            both_low, both_high = np.maximum(low,other[0]), np.minimum(high,other[1])
            if not self.allow_single or (both_high > both_low).any():
                low,high = both_low,both_high
        votes = {m:np.maximum(0, high-np.maximum(low,q)) for m,q in first.items()}
        # Один результат должен воспроизводиться в обеих половинах предположений.
        leaders = [max(votes, key=lambda m:(votes[m][i::2].sum(),m == parent)) for i in (0,1)]
        return leaders[0] if leaders[0] == leaders[1] else parent


class NearestThreshold(ThresholdApproach):
    allow_single = True
