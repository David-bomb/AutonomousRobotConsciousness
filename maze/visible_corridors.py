"""Выбор продолжений по частоте тупиков, поворотов и развилок в памяти робота."""
from functools import lru_cache
from math import exp, log

import numpy as np

from .corridor_departure import LongCorridors, corridor_curves, corridor_samples, corridor_tree
from .feasible_windows import first_hits
from .terrain_trials import motifs, observed_motifs


@lru_cache(maxsize=32)
def visible_curves(memory, target, points):
    masks = (*corridor_samples(memory, target, corridor_tree), *corridor_samples(memory, target, None))
    if not masks:
        return corridor_curves(memory, target, points, corridor_tree)
    observed, unseen, shifts = observed_motifs(memory)
    width = len(memory[0])
    ids = {y*width+x: (x,y) for x,y in points}
    terminals = sum(1 << i for i in ids)
    curves = {p: np.zeros(101) for p in points}
    logs = []
    for mask in masks:
        sample = motifs(mask, unseen, shifts)
        total = sum(sample) + len(sample)
        # Окна 3×3 перекрываются. Используем ту же поправку на число
        # независимых наблюдений, что при сравнении рисунков дорог в E-0010.
        logs.append(sum(n * log((m+1)/total) for n,m in zip(observed, sample)) / 9)
    peak = max(logs)
    weights = [exp(value-peak) for value in logs]
    for mask, weight in zip(masks, weights):
        for i,d in first_hits(mask, target[1]*width+target[0], terminals, shifts, 100).items():
            curves[ids[i]][d] += weight
    if not any(row.any() for row in curves.values()):
        return corridor_curves(memory, target, points, corridor_tree)
    return {p: row.cumsum()/sum(weights) for p,row in curves.items()}


class VisibleCorridors(LongCorridors):
    probabilities = staticmethod(visible_curves)
