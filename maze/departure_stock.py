"""Выбор запаса при выезде по нескольким известным подходам к одной границе."""
from .alternate_gates import GuaranteedProbe, OneSpareProbe
from .corridor_departure import CorridorGates


class ProvisionedGates(CorridorGates):
    def select_gate(self, view, goal, gates, trips):
        curves = self.probabilities(view.memory,goal,gates)
        by_gate = {}
        for gate,move,stock,total,leg in trips:
            chance = curves[gate][stock]
            if not chance:
                continue
            rank = chance,stock,-total,-leg
            if gate not in by_gate or rank > by_gate[gate][0]:
                by_gate[gate] = rank,move
        if not by_gate:
            return super().select_gate(view,goal,gates,trips)
        # Сравнение разных выходов остаётся прежним; к одному выходу запас
        # после заправки предпочтительнее при одинаковой оценке числа финишей.
        def departure(offer):
            (chance,_,travel,leg),_ = offer
            return chance,travel,leg
        return max(by_gate.values(),key=departure)[1]


class MarginGates(CorridorGates):
    def select_gate(self, view, goal, gates, trips):
        curves = self.probabilities(view.memory,goal,gates)
        best = None
        for gate,move,stock,total,leg in trips:
            curve = curves[gate]
            # Сумма вероятностей до stock-1 даёт средний положительный остаток
            # ходов после достижения цели во всех предполагаемых продолжениях.
            rank = curve[stock],curve[:stock].sum(),-total,-leg
            if rank[0] and (best is None or rank > best[0]):
                best = rank,move
        return best[1] if best else super().select_gate(view,goal,gates,trips)


class ProvisionedProbe(ProvisionedGates, GuaranteedProbe):
    """Сохранять общий подход к сервису и выезжать от него с наибольшим запасом."""


class ProvisionedSpare(ProvisionedGates, OneSpareProbe):
    """Оставлять запас на разведку как перед обслуживанием, так и после него."""
