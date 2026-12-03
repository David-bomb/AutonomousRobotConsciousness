"""Объединить возможные выезды, до которых ведёт одна и та же первая команда."""
from functools import lru_cache

import numpy as np

from .corridor_departure import CorridorGates, corridor_samples, corridor_tree
from .feasible_windows import first_hits
from .route_witness import geometry


@lru_cache(maxsize=64)
def onward_lengths(memory, goal, gates):
    width = len(memory[0])
    shifts, _ = geometry(width, len(memory))
    indices = {y*width+x: j for j,(x,y) in enumerate(gates)}
    terminals = sum(1 << i for i in indices)
    masks = corridor_samples(memory, goal, corridor_tree)
    beyond = np.full((len(gates), len(masks)), 101, dtype=int)
    for j, mask in enumerate(masks):
        for i,d in first_hits(mask, goal[1]*width+goal[0], terminals, shifts, 100).items():
            beyond[indices[i], j] = d
    return beyond


class GateChoices(CorridorGates):
    largest_reserve = False

    def select_gate(self, view, goal, gates, trips):
        routes = onward_lengths(view.memory, goal, gates)
        moves = tuple(dict.fromkeys(move for _,move,_,_,_ in trips))
        if not routes.size or len(moves) < 2:
            return super().select_gate(view, goal, gates, trips)
        gate_index = {p:i for i,p in enumerate(gates)}
        ranks = np.full((len(moves), routes.shape[1]), np.inf)
        for gate, move, stock, total, _ in trips:
            beyond = routes[gate_index[gate]]
            if self.largest_reserve:
                # Запас в целых ходах; при равном запасе выбираем короткую поездку.
                rank = (beyond-stock) + total/(1+total)
            else:
                rank = total + beyond
            i = moves.index(move)
            ranks[i] = np.minimum(ranks[i], np.where(beyond <= stock, rank, np.inf))
        best = ranks.min(axis=0)
        winners = np.isfinite(best) & (ranks == best)
        votes = (winners / np.maximum(1, winners.sum(axis=0))).sum(axis=1)
        leaders = [move for move, value in zip(moves, votes) if np.isclose(value, votes.max())]
        if len(leaders) == 1:
            return leaders[0]
        return super().select_gate(view, goal, gates, trips)


class GateReserve(GateChoices):
    largest_reserve = True
