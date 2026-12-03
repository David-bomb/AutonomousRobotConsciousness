"""Оценить длину неизвестного участка по текущему измеренному обходу."""
from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .corridor_departure import CorridorGates
from .gauge_exits import measured_scale, scaled_graph
from .grid import destination


@lru_cache(maxsize=128)
def calibrated_field(memory, origin, readings, targets):
    width = len(memory[0])
    index = origin[1]*width + origin[0]
    scale = measured_scale(memory, origin, readings)
    # Путь через уже выбранную соседнюю клетку не должен немедленно
    # возвращаться в исходную точку. Обратная волна там останавливается.
    graph = scaled_graph(memory, scale, (index,))
    return dijkstra(graph, indices=[y*width+x for x,y in targets], min_only=True)


class CalibratedApproach(CorridorGates):
    both_readings = False

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        if readings[kind] is None or min(stocks[kind], stocks[1-kind]-1)-readings[kind] >= 2:
            return parent
        gauges = readings if self.both_readings else tuple(v if i == kind else None for i,v in enumerate(readings))
        field = calibrated_field(view.memory, view.position, gauges, sites[kind])
        errors = {}
        for move in options:
            x,y = destination(view.memory, view.position, move)
            errors[move] = abs(1 + field[y*len(view.memory[0])+x] - readings[kind])
        best = min(errors.values())
        moves = [m for m,error in errors.items() if np.isclose(error, best)]
        return moves[0] if len(moves) == 1 else parent


class CoupledCalibration(CalibratedApproach):
    both_readings = True
