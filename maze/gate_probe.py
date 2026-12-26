"""Физическая проба, после которой остаются достижимыми несколько возможных выходов."""
from collections import defaultdict
from math import inf

from .frontier_automaton import _paths
from .grid import destination
from .proven_approach import compatible_exits, service_field
from .service_sequence import SurveyOrder


class CoveredProbe(SurveyOrder):
    weighted = False
    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        own, other = (view.fuel, view.health) if kind == 0 else (view.health, view.fuel)
        budget, measured = min(own, other-1), readings[kind]
        # При запасе от двух ходов можно вернуться после любой одиночной пробы.
        if measured is None or not 0 <= budget - measured < 2 or len(options) < 2:
            return parent
        if service_field(view.memory, sites[kind]).get(view.position) == measured:
            return parent
        exits = compatible_exits(view.memory,view.position,measured,old[kind],prior,sites[kind])
        hypotheses = {(p, length, frozenset(first)) for p, _, length, first in exits}
        if not hypotheses:
            return parent
        weights = dict.fromkeys(options, 1.)
        if self.weighted:
            weights = self.direction_votes(view, readings, old, prior, sites)[kind]
        # Несколько дверей за одной развилкой делят вес этого направления.
        counts = defaultdict(int)
        for _, _, first in hypotheses:
            for m in first:
                counts[m] += 1
        def retained(move):
            after = destination(view.memory, view.position, move)
            roads = _paths(view.memory, after)
            return sum(sum(weights.get(m, 0.) / counts[m] for m in first)
                       for gate, prefix, first in hypotheses
                       if 1 + roads.get(gate, (inf,))[0] + measured - prefix <= budget)
        return max(options, key=lambda move:(round(retained(move), 12), move == parent))


class WeightedProbe(CoveredProbe):
    weighted = True
