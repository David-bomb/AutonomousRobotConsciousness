"""Наведение по возможным дорогам с учётом ошибки двух длин и их изменения."""
from .corridor_departure import LongCorridors
from .pattern_roads import pattern_votes


class StationSamples(LongCorridors):
    require_agreement = False

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view, readings, old, prior, sites, options, kind, default)
        stocks = view.fuel, view.health
        if readings[kind] is None or min(stocks[kind], stocks[1-kind]-1) - readings[kind] >= 2:
            return parent
        goal = view.position[0]+view.dx, view.position[1]+view.dy
        groups = pattern_votes(view.memory, view.position, readings, old, prior, sites, goal,
                               samples=128, mixed=True, split_votes=True)
        scores = [g[kind] for g in groups]
        if self.require_agreement:
            picks = {max(options, key=lambda m: (row.get(m, 0.), m == parent)) for row in scores}
            return picks.pop() if len(picks) == 1 else parent
        return max(options, key=lambda m: (sum(row.get(m, 0.) for row in scores), m == parent))


class AgreedSamples(StationSamples):
    require_agreement = True
