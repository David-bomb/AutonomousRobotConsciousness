"""Privileged train-only shortest paths for the period-two health simulator."""
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
import numpy as np
from maze.grid import destination, locations, wave
from maze.interface import Move

MOVES = tuple(Move)
INF = 10**8


class Teacher:
    def __init__(self, level):
        self.level = level
        self.sites = {p: symbol for symbol in "FR" for p in locations(level.grid, symbol)}
        self.sites[level.goal] = "B"
        self.distances = [{p: d for p, d, _ in wave(level.grid, locations(level.grid, c))}
                          for c in "FR"]
        self.edges = {p: tuple(q for move in MOVES if (q := destination(level.grid, p, move)) is not None)
                      for p in self.distances[0]}
        # A shortest first-contact path for each parity. Paths can return to their
        # starting service after leaving it. Directional controllers select legal moves.
        self.legs = {p: self._first_contacts(p) for p in self.sites}
        self.remaining = lru_cache(maxsize=32768)(self._remaining)

    def _first_contacts(self, target):
        lengths = {}
        queue = deque((q, 1) for q in self.edges[target])
        while queue:
            p, d = queue.popleft()
            key = p, d % 2
            if key in lengths:
                continue
            lengths[key] = d
            if p not in self.sites:
                queue.extend((q, d + 1) for q in self.edges[p] if (q, (d+1)%2) not in lengths)
        return lengths

    def _remaining(self, position, fuel, health, steps):
        if position == self.level.goal:
            return 0
        if min(fuel, health) <= 0:
            return INF
        # At the same position and parity, arrival with more of both resources
        # dominates a later, poorer visit. Each service leg runs through no other service.
        queue = [(0, position, fuel, health)]
        seen = {}
        while queue:
            n, p, f, h = heappop(queue)
            if p == self.level.goal:
                return n
            phase = (steps + n) % 2
            labels = seen.setdefault((p, phase), [])
            if any(a >= f and b >= h for a, b in labels):
                continue
            labels.append((f, h))
            budget = min(f, 2*h - phase)
            for q, lengths in self.legs.items():
                symbol = self.sites[q]
                for parity in (0, 1):
                    d = lengths.get((p, parity), INF)
                    if d > budget:
                        continue
                    nf = 100 if symbol == "F" else f - d
                    nh = 100 if symbol == "R" else h - (phase+d)//2
                    if q == self.level.goal or min(nf,nh) > 0:
                        heappush(queue, (n+d, q, nf, nh))
        return INF

    def scores(self, env):
        scores = np.full(8, INF, dtype=np.int32)
        level, grid = self.level, self.level.grid
        next_step = env.steps + 1
        for a, move in enumerate(MOVES):
            q = destination(grid, env.position, move)
            if q is None:
                continue
            cell = grid[q[1]][q[0]]
            f = 100 if cell == "F" else env.fuel-1
            h = 100 if cell == "R" else env.health-int(next_step%2 == 0)
            d = self.remaining(q, f, h, next_step)
            if d < INF and next_step+d <= env.limit:
                scores[a] = 1+d
        return scores

    def labels(self, env):
        scores = self.scores(env)
        viable = scores < INF
        return viable & (scores == scores.min()), viable

    def gradients(self, env):
        result = np.ones((8,2), dtype=np.int8)
        for a, move in enumerate(MOVES):
            q = destination(self.level.grid, env.position, move)
            if q is not None:
                for k, field in enumerate(self.distances):
                    result[a,k] = 1+field[q]-field[env.position]
        return result
