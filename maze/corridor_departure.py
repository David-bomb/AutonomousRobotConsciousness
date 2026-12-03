"""Выбор окна по запасу на путь через возможные продолжения видимых коридоров."""
from functools import lru_cache

import numpy as np

from .exact_worlds import pack
from .feasible_windows import first_hits
from .gate_probe import CoveredProbe
from .pattern_roads import cells_from_parts, patterns, road_parts, scaffold
from .route_witness import geometry
from .simple_exit_paths import simple_exit_probabilities
from .survey_departure import ReachableGates


def corridor_tree(memory, model, forced, rng):
    """Соединить участки сначала без новых развилок, затем оставшимися проходами."""
    centers, u, v, _, _, _, _ = scaffold(memory, model)
    parent = list(range(len(memory) * len(memory[0])))
    degree = dict.fromkeys(centers, 0)

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    used = forced.copy()
    def connect(i):
        a, b = u[i], v[i]
        left, right = root(a), root(b)
        if left != right or forced[i]:
            parent[left] = right
            degree[a] += 1
            degree[b] += 1
            used[i] = True

    for edge in np.flatnonzero(forced):
        connect(edge)
    order = rng.permutation(np.flatnonzero(~forced))
    for edge in order:
        if degree[u[edge]] < 2 and degree[v[edge]] < 2:
            connect(edge)
    for edge in order:
        if not used[edge]:
            connect(edge)
    return used


@lru_cache(maxsize=24)
def corridor_samples(memory, target, sampler, *, mixed=False):
    board, models, weights = patterns(memory, target)
    model = models[np.argmax(weights)]
    width, height = len(memory[0]), len(memory)
    if model is None:
        return ()
    sx, sy, ox, oy = model
    y, x = np.indices((height, width)).reshape(2, -1)
    off_street = (x % sx != ox) & (y % sy != oy)
    # Применимость гипотезы проверяется на всех уже открытых дорогах.
    if not mixed and np.any(off_street & (board != b"?") & (board != b"#")):
        return ()
    source = target[1] * width + target[0]
    rng = np.random.default_rng(42)
    masks = []
    for _ in range(48):
        tree, extra = road_parts(memory, model, rng, depth=True, tree_sampler=sampler)
        opened = cells_from_parts(memory, model, board, tree | extra, source)
        masks.append(pack(opened))
    return tuple(masks)


@lru_cache(maxsize=64)
def corridor_curves(memory, target, windows, sampler, *, mixed=False):
    width = len(memory[0])
    shifts, _ = geometry(width, len(memory))
    source = target[1] * width + target[0]
    indices = {p[1]*width+p[0]: p for p in windows}
    terminals = sum(1 << i for i in indices)
    lengths = {p: np.zeros(101) for p in windows}
    for mask in corridor_samples(memory, target, sampler, mixed=mixed):
        for index, distance in first_hits(mask, source, terminals, shifts, 100).items():
            lengths[indices[index]][distance] += 1
    if not any(row.any() for row in lengths.values()):
        return simple_exit_probabilities(memory, target, windows)
    return {p: row.cumsum() / 48 for p, row in lengths.items()}


class LongCorridors(CoveredProbe):
    """Оценить окно по доле продолжений дороги, укладывающихся в запас."""
    @staticmethod
    def probabilities(memory, target, windows):
        return corridor_curves(memory, target, windows, corridor_tree)


class DeepCorridors(CoveredProbe):
    @staticmethod
    def probabilities(memory, target, windows):
        return corridor_curves(memory, target, windows, None)


class OutpostCorridors(LongCorridors):
    """Учитывать новую станцию ещё при выезде от освоенной пары сервисов."""
    independent_outpost = True


class CorridorGates(ReachableGates, LongCorridors):
    """Сравнивать все выходы известной области с продолжениями длинных коридоров."""
