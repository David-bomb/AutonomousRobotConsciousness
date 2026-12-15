"""Резерв на физические пробы до станции, путь к которой ещё предстоит разведать."""
from functools import lru_cache
from math import ceil, inf

from .alternate_gates import GuaranteedProbe, OneSpareProbe
from .corridor_departure import CorridorGates
from .frontier_reserve import _lengths, _optimistic
from .grid import cell, destination, locations
from .interface import Move
from .pilot_automaton import Mode
from .service_contact import road_gates


@lru_cache(maxsize=256)
def extra_turns(memory, merge_open_turns=False):
    # На узкой дороге после прибытия есть один ход вперёд. При k равноправных
    # продолжениях ошибка с возвратом в среднем занимает k-1 лишних ходов.
    excess, observed = 1, 1
    for y, row in enumerate(memory):
        for x, symbol in enumerate(row):
            if symbol in "#?" or any(cell(memory, x+dx, y+dy) == "?" for dx, dy in (m.value for m in Move)):
                continue
            moves = [m for m in Move if destination(memory, (x, y), m) is not None]
            arms = len(moves)
            if merge_open_turns:
                # Доступная диагональ соединяет два соседних осевых хода.
                # Саму диагональ и одно дублирующее направление исключаем.
                # В полностью открытом кольце лишних рукавов также нет.
                arms -= 2 * sum(bool(dx and dy) for dx, dy in (m.value for m in moves))
            excess += max(0, arms - 2)
            observed += 1
    return excess / observed


class SearchReserve(CorridorGates):
    turn_rate = staticmethod(extra_turns)

    def preferred_order(self, view, goal):
        parent = super().preferred_order(view,goal)
        distances = view.fuel_distance, view.repair_distance
        if not all(distances) or max(distances) >= min(view.fuel,view.health):
            return parent
        known = _lengths(view.memory,view.position)
        gates = road_gates(view.memory,view.position)
        prefix = min((known[p] for p in gates), default=0)
        pressure = []
        for kind,stock,d in zip("FR",(view.fuel,view.health),distances):
            confirmed = min((known.get(p,inf) for p in locations(view.memory,kind)),default=inf)
            allowance = 0 if confirmed == d else ceil(max(0,d-prefix)*self.turn_rate(view.memory))
            pressure.append(stock-d-allowance)
        if min(pressure) <= 0 < max(pressure):
            return (Mode.FUEL,Mode.REPAIR)[pressure.index(min(pressure))]
        return parent


class ReservedSequence(SearchReserve):
    def preferred_order(self, view, goal):
        parent = super().preferred_order(view,goal)
        df,dr = view.fuel_distance,view.repair_distance
        if not df or not dr or max(df,dr)>=min(view.fuel,view.health):
            return parent
        # Переход между двумя ещё не соединёнными станциями может требовать
        # проб даже при известной верхней границе физической длины через робота.
        between = df+dr
        known = _lengths(view.memory,view.position)
        first = [min((known.get(p,inf) for p in locations(view.memory,k)),default=inf) for k in "FR"]
        reserve = 0 if first == [df,dr] else ceil(between*extra_turns(view.memory))
        fuel_first = df+between+reserve <= view.health and between+reserve < 100
        repair_first = dr+between+reserve <= view.fuel
        if fuel_first != repair_first:
            return Mode.FUEL if fuel_first else Mode.REPAIR
        return parent


def district_turns(memory):
    """Соседние дороги, сообщающиеся в видимом окне, образуют один рукав."""
    return extra_turns(memory, merge_open_turns=True)


class JunctionOrder(SearchReserve):
    turn_rate = staticmethod(district_turns)

    def preferred_order(self, view, goal):
        choice = super().preferred_order(view,goal)
        if choice is None:
            return None
        k = int(choice == Mode.REPAIR)
        ds = view.fuel_distance,view.repair_distance
        known = _lengths(view.memory,view.position)
        other = min((known.get(p,inf) for p in locations(view.memory,"RF"[k])),default=inf)
        # Короткий подтверждённый заезд сохраняет доступ к нужной станции,
        # если хватает запаса на возвращение в текущую точку и оставшуюся дорогу.
        if ds[k] is not None and other == ds[1-k] and 2*other+ds[k] <= (view.fuel,view.health)[k]:
            return CorridorGates.preferred_order(self,view,goal)
        return choice


class JunctionProbe(JunctionOrder, GuaranteedProbe):
    """Проверять порядок заездов и сохранять доступные подходы к выбранной станции."""


class JunctionSpare(JunctionOrder, OneSpareProbe):
    """Выбирать срочный сервис по числу развилок и различать пробу и обязательный ход."""


class FinishOrder(SearchReserve):
    """Срочный прямой заезд допустим, если после него ещё возможен финиш."""
    def preferred_order(self, view, goal):
        baseline = CorridorGates.preferred_order(self,view,goal)
        choice = super().preferred_order(view,goal)
        if choice is None or choice == baseline:
            return baseline
        kind = int(choice == Mode.REPAIR)
        stocks = view.fuel,view.health
        readings = view.fuel_distance,view.repair_distance
        distance,alternate = readings[kind],readings[1-kind]
        # Даже дорога через исходную точку сохраняет доступ к срочной станции.
        if 2*alternate + distance <= stocks[kind]:
            return baseline
        grid = _optimistic(view.memory)
        from_robot, to_goal = _lengths(grid,view.position),_lengths(grid,goal)
        # Заезд пополняет один ресурс. Хватит ли второго хотя бы в варианте
        # открытой дороги от любой совместимой ближайшей станции до цели?
        for site in locations(view.memory,"FR"[kind]):
            if from_robot.get(site,inf) <= distance and distance+to_goal.get(site,inf) <= stocks[1-kind]:
                return choice
        return baseline


class FinishProbe(FinishOrder, GuaranteedProbe):
    """Выбирать допустимый прямой заезд и сохранять возможность до него добраться."""


class FinishSpare(FinishOrder, OneSpareProbe):
    """При прямом заезде различать доступный боковой ход и обязательное продвижение."""
