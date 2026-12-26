"""Look ahead through a bounded set containing all possible ordinary wave9 observations."""
import ctypes as ct
from functools import lru_cache
from itertools import product

import numpy as np

from global_atlas import HERE, parent
from maze.grid import destination
from maze.interface import Move, Observation

MOVES = tuple(Move)


@lru_cache(1)
def library():
    fn = ct.CDLL(str(HERE / "next_readings.dll")).next_readings
    fn.argtypes = [ct.c_char_p] + [ct.c_int] * 10 + [np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")]
    fn.restype = ct.c_int
    return fn


@lru_cache(8192)
def ranges(memory, pos, prev, target, goal, now, old):
    w = len(memory[0])
    to_index = lambda point: point[1] * w + point[0]
    out = np.empty(3, np.int32)
    ok = library()("".join(memory).encode(), w, len(memory),
                   *map(to_index, (pos, prev, target, goal)), *now,
                   *(-1 if x is None else x for x in old), out)
    assert ok == 1
    return tuple(tuple(int(d + n) for d in (-1, 0, 1) if mask & (1 << (d+1)))
                 for n, mask in zip(now, out[:2])) + (int(out[2]),)


def context(v, pair, a, phase):
    x, y = v.position
    motion = MOVES[a]
    possible = destination(v.window, (1, 1), motion)
    dx, dy = motion.value if possible is not None else (0, 0)
    q = x + dx, y + dy
    goal = x + v.dx, y + v.dy
    lx, ly = v.last_move.value if v.moved else (0, 0)
    prev = x-lx, y-ly
    tile = v.memory[q[1]][q[0]]
    fuel = 100 if possible is not None and tile == "F" else v.fuel-1
    health = 100 if possible is not None and tile == "R" else v.health-phase
    return q, goal, prev, possible is not None, fuel, health


@lru_cache(4096)
def windows(memory, q, goal, limit):
    w, h = len(memory[0]), len(memory)
    x, y = q
    coords = [(a, b) for b in range(y-1, y+2) for a in range(x-1, x+2)]
    fixed, unknown = {}, []
    for a, b in coords:
        if not (0 < a < w-1 and 0 < b < h-1):
            fixed[a,b] = "#"
        elif (a,b) == goal:
            fixed[a,b] = "B"
        elif memory[b][a] == "?":
            unknown.append((a,b))
        else:
            fixed[a,b] = memory[b][a]
    if len(unknown) > limit:
        return None
    variants = []
    for tiles in product(".#", repeat=len(unknown)):
        values = fixed | dict(zip(unknown, tiles))
        line = "".join(values[p] for p in coords)
        view = tuple(line[i:i+3] for i in (0,3,6))
        rows = list(memory)
        for (a,b), tile in values.items():
            if 0 <= a < w and 0 <= b < h and rows[b][a] != tile:
                rows[b] = rows[b][:a] + tile + rows[b][a+1:]
        variants.append((tuple(rows), view))
    return variants


def proved(v, pair, action, phase, depth, unknown_limit, budget):
    q, goal, prev, moved, fuel, health = context(v, pair, action, phase)
    if q == goal:
        return False
    if min(fuel, health) <= 0:
        return True
    stocks = fuel, 2*health-(1-phase)
    now = v.fuel_distance, v.repair_distance
    f, r, goal_distance = ranges(v.memory, v.position, prev, q, goal, now, pair)
    if not f or not r:
        return False

    def exhausted(fd, rd):
        return ((goal_distance > stocks[0] and fd > stocks[0]) or
                (goal_distance > stocks[1] and rd > stocks[1]))

    if all(exhausted(fd, rd) for fd, rd in product(f, r)):
        return True
    if depth <= 1 or not budget[0]:
        return False
    variants = windows(v.memory, q, goal, unknown_limit)
    if variants is None:
        return False
    for memory, window in variants:
        nf, nr, _ = ranges(memory, v.position, prev, q, goal, now, pair)
        for fd, rd in product(nf, nr):
            if exhausted(fd, rd):
                continue
            if budget[0] <= 0:
                return False
            budget[0] -= 1
            following = Observation(memory, window, q, goal[0]-q[0], goal[1]-q[1],
                                    fd, rd, fuel, health, MOVES[action], moved)
            next_action = int(parent().adjust(following, now).argmax())
            if not proved(following, now, next_action, 1-phase, depth-1, unknown_limit, budget):
                return False
    return True


@lru_cache(4096)
def certificate(v, pair, action, depth=4, unknown_limit=2, budget=24):
    return all(proved(v, pair, action, phase, depth, unknown_limit, [budget]) for phase in (0,1))
