"""Выбор подхода по дорогам измеренной длины к выбранному виду станции."""
from dataclasses import replace

from .bridge_automaton import bridge_evidence
from .corridor_departure import LongCorridors
from .pilot_automaton import Mode
from .resource_automaton import Service
from .street_trunk import alternatives


class StationBridge(LongCorridors):
    only_last_probe = True

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        stocks = view.fuel, view.health
        distance = readings[kind]
        if distance is None or self.only_last_probe and min(stocks[kind], stocks[1-kind]-1)-distance >= 2:
            return super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        service = Service((Mode.FUEL, Mode.REPAIR)[kind], stocks[kind], distance, sites[kind])
        goal = view.position[0]+view.dx, view.position[1]+view.dy
        votes = dict.fromkeys(options, 0.)
        for weight, grid in alternatives(view.memory, goal):
            sketch = replace(view, memory=grid)
            scores = (bridge_evidence(sketch, service, old[kind], True)
                      or bridge_evidence(sketch, service, old[kind]))
            for move in votes:
                votes[move] += weight * scores.get(move, 0.)
        best = max(votes.values())
        leaders = [m for m in votes if votes[m] == best]
        if len(leaders) == 1:
            return leaders[0]
        return super().rank_directions(view, readings, old, prior, sites, options, kind, default)


class EarlyBridge(StationBridge):
    only_last_probe = False
