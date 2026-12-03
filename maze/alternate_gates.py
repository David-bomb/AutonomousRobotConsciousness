"""Выбор выезда с возможностью доехать до другого после осмотра окна."""
from functools import lru_cache

import numpy as np

from .corridor_departure import CorridorGates, corridor_samples, corridor_tree
from .frontier_reserve import _lengths
from .gate_choices import onward_lengths
from .grid import cell, destination
from .mixed_corridors import MixedCorridors
from .proven_approach import compatible_exits, service_field
from .station_samples import AgreedSamples


@lru_cache(maxsize=64)
def sampled_windows(memory, goal, gates):
    width = len(memory[0])
    worlds = corridor_samples(memory, goal, corridor_tree)
    groups = {}
    for x, y in gates:
        unknown = sum(1 << (j*width+i) for j in range(max(0,y-1), min(len(memory),y+2))
                      for i in range(max(0,x-1), min(width,x+2)) if cell(memory,i,j) == "?")
        by_window = {}
        for index, world in enumerate(worlds):
            by_window.setdefault(world & unknown, []).append(index)
        groups[x,y] = tuple(by_window.values())
    return groups


class AlternateGates(CorridorGates):
    """В каждом возможном окне принять одно решение по одинаковым наблюдениям."""
    def select_gate(self, view, goal, gates, trips):
        lengths = onward_lengths(view.memory, goal, gates)
        if not lengths.size or len(gates) < 2:
            return super().select_gate(view, goal, gates, trips)
        windows = sampled_windows(view.memory, goal, gates)
        best = None
        for gate, move, stock, total, leg in trips:
            to_gates = _lengths(view.memory, gate)
            offsets = np.array([to_gates[p] for p in gates])
            feasible = lengths + offsets[:,None] <= stock
            score = sum(feasible[:,group].sum(axis=1).max() for group in windows[gate])
            direct = feasible[gates.index(gate)].sum()
            rank = score, direct, -total, -leg
            if score and (best is None or rank > best[0]):
                best = rank, move
        return best[1] if best else super().select_gate(view, goal, gates, trips)


class AgreedGates(CorridorGates, AgreedSamples):
    """У станции сравнивать две группы возможных дорог, после обслуживания — все выезды."""


class CoversEachExit:
    """Если ход оставляет доступ ко всем возможным кратчайшим дорогам, сохранить его."""
    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        chosen = super().rank_directions(view,readings,old,prior,sites,options,kind,default)
        stocks = view.fuel,view.health
        budget = min(stocks[kind],stocks[1-kind]-1)
        distance = readings[kind]
        if distance is None or not 0 <= budget-distance < 2:
            return chosen
        if service_field(view.memory,sites[kind]).get(view.position) == distance:
            return chosen
        ends = {(p,leg) for p,_,leg,_ in compatible_exits(
            view.memory,view.position,distance,old[kind],prior,sites[kind])}
        if not ends:
            return chosen
        def covers(move):
            known = _lengths(view.memory,destination(view.memory,view.position,move))
            return all(1+known[p]+distance-leg <= budget for p,leg in ends)
        if covers(chosen):
            return chosen
        return next((move for move in (default,*options) if move in options and covers(move)),chosen)


class GuaranteedProbe(CoversEachExit, AgreedGates):
    """При нескольких недоказанных направлениях использовать согласие групп дорог."""


class MixedProbe(MixedCorridors, GuaranteedProbe):
    """Сохранять общий подход к станции и учитывать коридоры за видимыми комнатами."""


class OneSpareProbe(GuaranteedProbe):
    """Различать пробу с боковым ходом и безусловное сокращение пути."""
    def rank_directions(self, view, readings, old, prior, sites, options, kind, default):
        stocks = view.fuel,view.health
        if readings[kind] == min(stocks[kind],stocks[1-kind]-1):
            return CorridorGates.rank_directions(self,view,readings,old,prior,sites,options,kind,default)
        return super().rank_directions(view,readings,old,prior,sites,options,kind,default)
