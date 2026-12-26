"""Проверка запаса на путь от одной станции к другой через известную позицию."""
from .frontier_reserve import _lengths, _optimistic
from .leg_automaton import toward_service
from .pilot_automaton import Mode
from .resource_automaton import Service
from .renewable_routes import two_step_routes
from .survey_departure import side_windows
from .unseen_approach import UnseenReturn


class GuaranteedOrder(UnseenReturn):
    """Предпочесть порядок, для которого хватает запаса даже на обратный путь через робота."""
    fuel_first = False

    def preferred_order(self, view, goal):
        df, dr = view.fuel_distance, view.repair_distance
        if not df or not dr or max(df, dr) >= min(view.health, view.fuel):
            return None
        # Дорога от ближайшей F к ближайшей R через фактическую позицию
        # имеет длину df + dr; обход в неизвестной части может быть короче.
        between = df + dr
        fuel_then_repair = df + between <= view.health and between < 100
        repair_then_fuel = dr + between <= view.fuel
        if self.fuel_first and fuel_then_repair:
            return Mode.FUEL
        if fuel_then_repair != repair_then_fuel:
            return Mode.FUEL if fuel_then_repair else Mode.REPAIR
        return None

    def _fallback_move(self, view, goal, stops):
        previous = self._fallback.last_lengths.copy()
        active, returning = self._fallback.mode, self._fallback.returning
        proposed = super()._fallback_move(view, goal, stops)
        mode = self.preferred_order(view, goal)
        if mode is None or self._fallback.mode == mode:
            return proposed
        df, dr = view.fuel_distance, view.repair_distance
        symbol, stock, length = ("F", view.fuel, df) if mode == Mode.FUEL else ("R", view.health, dr)
        if (100 if symbol == "F" else 200 - (view.health-length)%2) - stock <= length:
            return proposed
        field = _lengths(_optimistic(view.memory), view.position)
        sites = tuple(p for p,k in stops if k == symbol and field.get(p, float("inf")) <= length)
        service = Service(mode, stock, length, sites)
        old = previous.get(mode) if view.moved else None
        move, back = toward_service(view, service, old, returning and active == mode)
        if move is None:
            return proposed
        self._fallback.mode, self._fallback.returning = mode, back
        self.activity = "Порядок станций с запасом на возврат — " + mode.value
        return self.refine_approach(view, service, previous, back, move)


class FuelBeforeRepair(GuaranteedOrder):
    fuel_first = True


class SurveyOrder(GuaranteedOrder):
    extra_lookouts = staticmethod(side_windows)


def renewable_stops(memory, stops):
    # Верхняя из двух потребностей подтверждает возвращение при любой чётности.
    return {p:(kind, max(needs)) for p,(kind,needs) in two_step_routes(memory, stops).items()
            if max(needs) < float("inf")}


class NetworkSurvey(SurveyOrder):
    return_sites = staticmethod(renewable_stops)
