"""Контроллер E-0018. Граница восприятия отделена от симулятора."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from maze.interface import Grid, Move, Observation, Point


@dataclass(frozen=True, slots=True)
class BlindView:
    memory: Grid
    window: Grid
    position: Point
    dx: int
    dy: int
    fuel_distance: int | None
    repair_distance: int | None
    last_move: Move | None
    moved: bool | None

    @classmethod
    def observe(cls, obs: Observation):
        return cls(obs.memory, obs.window, obs.position, obs.dx, obs.dy,
                   obs.fuel_distance, obs.repair_distance, obs.last_move, obs.moved)


MOVES = tuple(Move)
OFFSETS = np.array([m.value for m in MOVES])
PARAMS = ("bias", "relative_goal", "relative_other", "serviced", "other_serviced",
          "keep_mode", "service_length", "goal_known", "alone")
# Начальное геометрическое правило, отдельно измеряется до обучения.
INITIAL = np.array([
    [-0.55, 1.15, .55, -8., .4, .75, -.4, -.35, 0.],
    [-0.65, 1.05, .50, -8., .4, .75, -.4, -.35, 0.],
])


@lru_cache(maxsize=32)
def edges(height, width):
    """Геометрия прямоугольника без сведений о стенах."""
    cells = np.arange(width * height).reshape(height, width)
    parts = [[] for _ in range(4)]
    for dx, dy in OFFSETS:
        x0, x1 = max(0, -dx), min(width, width - dx)
        y0, y1 = max(0, -dy), min(height, height - dy)
        if x1 <= x0 or y1 <= y0:
            continue
        arrays = (cells[y0:y1, x0:x1], cells[y0+dy:y1+dy, x0+dx:x1+dx],
                  cells[y0:y1, x0+dx:x1+dx], cells[y0+dy:y1+dy, x0:x1])
        for part, arr in zip(parts, arrays):
            part.append(arr.ravel())
    return tuple(np.concatenate(part) if part else np.empty(0, int) for part in parts)


class Fields:
    """Поля строятся заново только при изменении видимой памяти."""

    def __init__(self, view):
        self.memory = view.memory
        self.h, self.w = len(view.memory), len(view.memory[0])
        n = self.h * self.w
        cells = np.frombuffer("".join(view.memory).encode("ascii"), dtype=np.uint8)
        start, end, side1, side2 = edges(self.h, self.w)
        wall = cells == ord("#")
        allowed = ~(wall[start] | wall[end] | wall[side1] | wall[side2])
        unknown = cells == ord("?")
        speculative = unknown[start] | unknown[end] | unknown[side1] | unknown[side2]

        def graph(mask, weights):
            return csr_matrix((weights, (start[mask], end[mask])), shape=(n, n))

        # Одинаковая длина всех реальных ходов. Вес 1.8 выражает только
        # предпочтение запомненной дороги при планировании по неполному снимку.
        predicted = graph(allowed, 1. + .8 * speculative[allowed])
        certain = allowed & ~speculative
        known = graph(certain, np.ones(certain.sum()))
        goal = (view.position[1] + view.dy) * self.w + view.position[0] + view.dx
        sites = ([goal], np.flatnonzero(cells == ord("F")), np.flatnonzero(cells == ord("R")))

        def distance(matrix, sources, unweighted=False):
            if not len(sources):
                return np.full(n, np.inf)
            return dijkstra(matrix, indices=sources, min_only=True, unweighted=unweighted)

        self.estimate = [distance(predicted, points) for points in sites]
        self.known = [distance(known, points) for points in sites]
        self.lower = [None] + [distance(predicted, points, True) for points in sites[1:]]

    def neighbors(self, view):
        x, y = view.position
        neighbors = []
        for i, (dx, dy) in enumerate(OFFSETS):
            nx, ny = x + dx, y + dy
            if (0 <= nx < self.w and 0 <= ny < self.h and
                    view.window[1+dy][1+dx] != "#" and
                    view.window[1][1+dx] != "#" and view.window[1+dy][1] != "#"):
                neighbors.append((i, ny * self.w + nx))
        return neighbors


class Policy:
    def __init__(self, weights):
        self.weights = np.array(weights, dtype=float).reshape(INITIAL.shape)
        self.visited = [False, False]
        self.mode = 0
        self.fields = None

    def choose(self, view: BlindView) -> Move:
        if type(view) is not BlindView:
            raise TypeError("Политика принимает только BlindView")
        on = view.window[1][1]
        if on in ("F", "R"):
            self.visited["FR".index(on)] = True
        if self.fields is None or self.fields.memory != view.memory:
            self.fields = Fields(view)
        fields = self.fields
        pos = view.position[1] * fields.w + view.position[0]
        neighbors = fields.neighbors(view)
        if not neighbors:
            return MOVES[0]
        actions, dest = np.array(neighbors).T
        goal = fields.estimate[0][pos]
        distances = (view.fuel_distance, view.repair_distance)
        scores = []
        for k in range(3):
            route = fields.estimate[k]
            if not np.isfinite(route[pos]):
                continue
            priority = 0.
            if k:
                i = k - 1
                d, other = distances[i], distances[1-i]
                if d is None or d == 0:
                    continue
                log_d = np.log2(1 + d)
                features = [1., np.log2(1 + goal) - log_d if np.isfinite(goal) else 0.,
                            np.log2(1 + other) - log_d if other is not None else 0.,
                            self.visited[i], self.visited[1-i], self.mode == k,
                            np.log2(1 + d / 10), np.isfinite(fields.known[0][pos]), other is None]
                priority = float(self.weights[i] @ features)
                if fields.known[k][pos] == d:
                    route = fields.known[k]
            length = route[dest]
            if not np.any(np.isfinite(length)):
                continue
            deficit = length - np.min(length)
            if k:
                # Сравнение нижней границы, вычисленной по памяти, с одним
                # реальным текущим показанием. Соседние датчики не опрашиваются.
                deficit = deficit + 1.4 * (fields.lower[k][dest] >= distances[k-1])
            if view.moved and view.last_move is not None:
                prev = view.last_move.value
                back = np.all(OFFSETS[actions] == (-prev[0], -prev[1]), axis=1)
                deficit = deficit + .08 * back
            scores.append((priority - deficit, k))
        if not scores:
            return MOVES[actions[0]]
        options = np.stack([s for s, _ in scores])
        idx, move = np.unravel_index(np.argmax(options), options.shape)
        self.mode = scores[idx][1]
        return MOVES[actions[move]]
