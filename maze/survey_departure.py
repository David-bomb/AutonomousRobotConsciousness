"""Разведка из обслуживаемой области и выбор выхода при нехватке запаса на возврат."""
from functools import lru_cache

from .excursion_automaton import lookouts
from .frontier_automaton import _arrive, _frontiers, _paths, _service_states
from .frontier_reserve import _lengths, _optimistic
from .grid import cell
from .pilot_automaton import Mode
from .service_contact import road_gates
from .unseen_approach import UnseenReturn


@lru_cache(maxsize=96)
def side_windows(memory, goal):
    usual = lookouts(memory, goal)
    optimistic = _lengths(_optimistic(memory), goal)
    return {p: optimistic[p] for p in _frontiers(memory) if p not in usual and p in optimistic}


class SurveyWindows(UnseenReturn):
    extra_lookouts = staticmethod(side_windows)


class ReachableGates(UnseenReturn):
    """Оценить выходы всей известной области, включая пути через другое окно."""
    def select_gate(self, view, goal, gates, trips):
        chances = self.probabilities(view.memory, goal, gates)
        best = None
        for gate, move, stock, total, leg in trips:
            score = chances[gate][stock]
            rank = score, -total, -leg
            if score and (best is None or rank > best[0]):
                best = rank, move
        return best[1] if best is not None else None

    def arrivals_at_gates(self, view, gates, stops):
        for length, fuel, health, first, roads in _service_states(
                view.memory, view.position, view.fuel, view.health, stops, 2):
            for gate in gates:
                leg, move = roads[gate]
                after = _arrive(cell(view.memory, *gate), leg, fuel, health, 2) if leg else (fuel, health)
                if after is None or (first or move) is None:
                    continue
                yield gate, first or move, after, length+leg, leg

    def plan_gate(self, view, goal, gates, stops):
        trips = [(gate, move, min(after), total, leg) for gate, move, after, total, leg
                 in self.arrivals_at_gates(view, gates, stops)]
        return self.select_gate(view, goal, gates, trips)

    def _reconsider_sortie(self, view, goal, stops, planned):
        gates = road_gates(view.memory, view.position)
        if not gates or goal in _paths(view.memory, view.position):
            return super()._reconsider_sortie(view, goal, stops, planned)
        chosen = self.plan_gate(view, goal, gates, stops)
        if chosen is None:
            return super()._reconsider_sortie(view, goal, stops, planned)
        self._fallback.mode = Mode.GOAL
        self._fallback.returning = False
        self._fallback.last_lengths = {Mode.FUEL:view.fuel_distance, Mode.REPAIR:view.repair_distance}
        self.activity = "Выход из обследованной области"
        return chosen
