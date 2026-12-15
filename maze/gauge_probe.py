"""Выбор физической пробы с учётом следующего показания длины до станции."""
from collections import defaultdict
from functools import lru_cache

from .corridor_departure import CorridorGates
from .frontier_reserve import _lengths
from .grid import destination
from .interface import Move
from .proven_approach import compatible_exits, service_field


def probe_decision(memory, position, distance, spare, gates, masses, options, parent):
    fields = [_lengths(memory,gate) for gate in gates]
    remaining = [distance-field[position] for field in fields]
    @lru_cache(None)
    def moves(p):
        return [(m,q) for m in Move if (q:=destination(memory,p,m)) is not None]

    @lru_cache(None)
    def response(p, ids, stock, depth):
        if not ids:
            return 0.
        values = [score(q,ids,stock-1,depth) for _,q in moves(p)]
        return max(values,default=0.)

    def score(q, ids, stock, depth):
        complete = 0.
        groups = defaultdict(list)
        for j in ids:
            measured = fields[j][q]+remaining[j]
            if measured > stock:
                continue
            if q == gates[j] or not depth:
                complete += masses[j]
            else:
                groups[measured].append(j)
        # Разные показания после реального шага разрешают разные следующие команды.
        return complete + sum(response(q,tuple(group),stock,depth-1) for group in groups.values())

    ids = tuple(range(len(gates)))
    # Одну ошибочную пробу и возврат можно различить за два следующих шага.
    ranks = {m:score(q,ids,distance+spare-1,2) for m,q in moves(position) if m in options}
    return max(ranks,key=lambda m:(round(ranks[m],12),m == parent))


class GaugeProbe(CorridorGates):
    use_direction_weights = False

    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        parent = super().rank_directions(view,readings,old,prior,sites,options,kind,default)
        distance = readings[kind]
        stocks = view.fuel,view.health
        if distance is None:
            return parent
        spare = min(stocks[kind],stocks[1-kind]-1)-distance
        if not 0 <= spare < 4 or service_field(view.memory,sites[kind]).get(view.position) == distance:
            return parent
        exits = compatible_exits(view.memory,view.position,distance,old[kind],prior,sites[kind])
        firsts = {}
        for gate,_,_,heads in exits:
            firsts.setdefault(gate,set()).update(heads)
        if len(firsts) < 2:
            return parent
        weights = (self.direction_votes(view,readings,old,prior,sites)[kind]
                   if self.use_direction_weights else dict.fromkeys(options,1.))
        counts = {m:sum(m in heads for heads in firsts.values()) for m in options}
        masses = [sum(weights.get(m,0.)/counts[m] for m in heads if counts.get(m)) for heads in firsts.values()]
        return probe_decision(view.memory,view.position,distance,spare,tuple(firsts),masses,options,parent)


class WeightedGaugeProbe(GaugeProbe):
    use_direction_weights = True
