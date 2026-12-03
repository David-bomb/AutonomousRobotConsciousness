"""Устранить влияние ориентации сетки на последний выбор направления у сервиса."""
from collections import Counter
from dataclasses import replace

from .corridor_departure import CorridorGates
from .grid import cell, locations
from .interface import Move
from .symmetric_roads import oriented_grids


class FrameApproach(CorridorGates):
    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        rank = super().rank_directions
        parent = rank(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        if readings[kind] is None or min(stocks[kind], stocks[1-kind]-1)-readings[kind] >= 2:
            return parent
        votes = Counter()
        for memory, offset, east, south in oriented_grids(view.memory):
            def vector(x, y):
                return (x*east[0]+y*south[0], x*east[1]+y*south[1])
            def point(p):
                x, y = vector(*p)
                return x+offset[0], y+offset[1]
            forward = {m:Move(vector(*m.value)) for m in Move}
            x, y = point(view.position)
            dx, dy = vector(view.dx, view.dy)
            window = tuple("".join(cell(memory, x+i, y+j) for i in (-1,0,1)) for j in (-1,0,1))
            frame = replace(view, memory=memory, window=window, position=(x,y), dx=dx, dy=dy,
                            last_move=forward.get(view.last_move))
            candidates = {forward[m]: value for m,value in options.items()}
            stations = tuple(tuple(locations(memory, mark)) for mark in "FR")
            selected = rank(frame, readings, old, point(prior) if prior is not None else None,
                            stations, candidates, kind, forward[default])
            votes[next(m for m in options if forward[m] == selected)] += 1
        return max(options, key=lambda m: (votes[m], m == parent))
