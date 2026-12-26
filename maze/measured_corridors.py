"""Сверка мысленных продолжений дорог с двумя реальными показаниями."""
from functools import lru_cache
from math import isfinite

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .corridor_departure import LongCorridors, corridor_samples, corridor_tree
from .feasible_windows import first_hits
from .grid import destination, locations
from .road_hypotheses import lattice
from .room_lengths import room_samples
from .route_witness import geometry


@lru_cache(maxsize=192)
def gauge_fields(memory, mask):
    height, width = len(memory), len(memory[0])
    size = width * height
    opened = np.unpackbits(np.frombuffer(mask.to_bytes((size+7)//8, "little"), dtype=np.uint8),
                           bitorder="little", count=size)
    edges = lattice(width, height)
    u, v = edges[:2, opened[edges].all(axis=0)]
    graph = coo_matrix((np.ones(len(u)), (u, v)), shape=(size, size)).tocsr()
    return tuple(dijkstra(graph, directed=False, unweighted=True, min_only=True,
                          indices=[y*width+x for x,y in locations(memory, mark)]) for mark in "FR")


def fit(fields, position, readings, width):
    i = position[1]*width + position[0]
    return sum(abs(field[i] - actual) for field, actual in zip(fields, readings) if actual is not None)


class MeasuredDeparture(LongCorridors):
    def sortie_curves(self, view, goal, points):
        memory = view.memory
        width = len(memory[0])
        source = goal[1]*width + goal[0]
        indices = {y*width+x: (x,y) for x,y in points}
        terminals = sum(1 << i for i in indices)
        shifts, _ = geometry(width, len(memory))
        lengths = {p: np.zeros(101) for p in points}
        weight_sum = 0.
        for mask in corridor_samples(memory, goal, corridor_tree):
            error = fit(gauge_fields(memory, mask), view.position,
                        (view.fuel_distance, view.repair_distance), width)
            if not isfinite(error):
                continue
            weight = 1 / (1 + error)**2
            weight_sum += weight
            for i, d in first_hits(mask, source, terminals, shifts, 100).items():
                lengths[indices[i]][d] += weight
        if not any(row.any() for row in lengths.values()):
            return super().sortie_curves(view, goal, points)
        return {p: row.cumsum() / weight_sum for p, row in lengths.items()}


class MeasuredApproach(LongCorridors):
    def approach_samples(self, view, goal, readings, prior, old):
        return ((mask, 1.) for mask in corridor_samples(view.memory, goal, corridor_tree))

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        if readings[kind] is None or not 0 <= min(stocks[kind], stocks[1-kind]-1)-readings[kind] < 2:
            return parent
        goal = view.position[0]+view.dx, view.position[1]+view.dy
        width = len(view.memory[0])
        i = view.position[1]*width + view.position[0]
        votes = dict.fromkeys(options, 0.)
        for mask, weight in self.approach_samples(view, goal, readings, prior, old):
            fields = gauge_fields(view.memory, mask)
            if fit(fields, view.position, readings, width) or prior and fit(fields, prior, old, width):
                continue
            field = fields[kind]
            for move in options:
                x, y = destination(view.memory, view.position, move)
                if field[y*width+x] < field[i]:
                    votes[move] += weight
        return max(votes, key=lambda m: (votes[m], m == parent))


class DoorwayApproach(MeasuredApproach):
    def approach_samples(self, view, goal, readings, prior, old):
        return room_samples(view.memory, goal, view.position, readings, prior, old)
