"""Очередность обслуживания по обязательности заезда и запасу на продолжение."""
from math import inf

from .frontier_reserve import _lengths, _optimistic
from .gate_probe import CoveredProbe
from .pilot_automaton import Mode


class EssentialStation(CoveredProbe):
    require_return = True

    def preferred_order(self, view, goal):
        inherited = super().preferred_order(view, goal)
        gauges = view.fuel_distance, view.repair_distance
        if not all(gauges):
            return inherited
        lower = _lengths(_optimistic(view.memory), goal).get(view.position, inf)
        stocks = view.fuel, view.health
        required = [i for i, stock in enumerate(stocks) if stock < lower]
        if len(required) != 1:
            return inherited
        i = required[0]
        distance = gauges[i]
        if distance > stocks[i] or distance >= stocks[1-i]:
            return inherited
        # Длина от первой станции ко второй через исходную позицию известна
        # сверху даже тогда, когда кратчайшие дороги ещё не видны.
        between = sum(gauges)
        capacity = 100 if i == 0 else 200 - (view.health - distance) % 2
        if self.require_return and (distance + between > stocks[1-i] or between >= capacity):
            return inherited
        return (Mode.FUEL, Mode.REPAIR)[i]


class DirectEssential(EssentialStation):
    require_return = False
