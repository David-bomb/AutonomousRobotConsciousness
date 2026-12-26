"""Запасы в ходах для расчётов внутри дискретного автомата."""
from math import inf

from .interface import Observation


class TwoStepView(Observation):
    """Внутреннее представление: health выражена числом ходов до исчерпания."""


def planning_period(view):
    return 2 if isinstance(view, TwoStepView) else 1


def full_health_moves(remaining, period):
    """Ремонт восстанавливает 100 единиц, сохраняя фазу расхода."""
    return 100 * period - (-remaining) % period


def service_requirements(kinds, legs, needs):
    """Минимум второго запаса после каждой станции при чётном и нечётном прибытии.

    Исходные пары needs описывают прямую дорогу к цели или возобновляемой паре.
    Через другие станции можно снизить требование ко второму запасу.
    """
    while True:
        changed = False
        for i, kind in enumerate(kinds):
            for phase in (0, 1):
                own, other = (100, 200 - phase) if kind == "F" else (200 - phase, 100)
                for j, length in enumerate(legs[i]):
                    if i == j or length == inf or length > min(own, other):
                        continue
                    onward = needs[j][(phase + length) % 2]
                    if kind == kinds[j]:
                        required = length + onward
                    elif own - length >= onward:
                        required = length
                    else:
                        continue
                    if required <= other and required < needs[i][phase]:
                        needs[i][phase] = required
                        changed = True
        if not changed:
            return needs


def goal_requirements(sites, fields):
    """Требования на станциях для одной предполагаемой сети дорог."""
    stations = sites[:-1]
    legs = [[int(fields[j, p]) if fields[j, p] < inf else inf
             for j in range(len(stations))] for _, p in stations]
    # На пути прямо к цели топливо всегда ограничивает длину ста ходами.
    needs = [[max(1, int(fields[-1, p])) if fields[-1, p] <= 100 else inf] * 2
             for _, p in stations]
    return service_requirements([kind for kind, _ in stations], legs, needs)
