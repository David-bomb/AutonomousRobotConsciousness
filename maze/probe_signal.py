"""Выбор пробы по следующему показанию и оставшимся подходам к сервису."""
from collections import Counter, defaultdict
from math import inf

from .frontier_automaton import _paths
from .gate_probe import CoveredProbe
from .grid import destination
from .interface import Move
from .proven_approach import compatible_exits


class ProbeSignal(CoveredProbe):
    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        budget = min(stocks[kind], stocks[1-kind]-1)
        measured = readings[kind]
        # За два будущих хода можно потерять максимум четыре хода запаса.
        if measured is None or not 0 <= budget-measured < 4 or len(options) < 2:
            return parent
        exits = compatible_exits(view.memory, view.position, measured, old[kind], prior, sites[kind])
        gates = {p: (measured-length, first) for p, _, length, first in exits}
        counts = Counter(move for _, first in gates.values() for move in first)

        def score(move):
            q = destination(view.memory, view.position, move)
            roads = _paths(view.memory, q)
            following = [_paths(view.memory, nxt) for direction in Move
                         if (nxt := destination(view.memory, q, direction)) is not None]
            # Каждое возможное показание выделяет свою группу продолжений.
            # После реального хода решение снова принимается по восприятию.
            groups = defaultdict(Counter)
            reached = 0.
            for gate, (suffix, first) in gates.items():
                predicted = roads.get(gate, (inf,))[0] + suffix
                if 1 + predicted > budget:
                    continue
                mass = sum(1 / counts[m] for m in first)
                if gate == q:
                    reached += mass
                    continue
                for i, onward in enumerate(following):
                    if 2 + onward.get(gate, (inf,))[0] + suffix <= budget:
                        groups[predicted][i] += mass
            return round(reached + sum(max(group.values()) for group in groups.values()), 12)

        return max(options, key=lambda move: (score(move), move == parent))
