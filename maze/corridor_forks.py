"""Оценка длины разведки с пробами боковых ответвлений на неизвестной дороге."""
from functools import lru_cache

import numpy as np

from .corridor_departure import LongCorridors, corridor_curves, corridor_samples, corridor_tree
from .exact_worlds import pack
from .grid import cell
from .route_witness import geometry


def mean_passage(board):
    opened = (board != b"#") & (board != b"?")
    roads = np.pad(opened, 1)
    unknown = np.pad(board == b"?", 1)
    h, w = board.shape
    degree = np.zeros((h, w), dtype=int)
    complete = opened.copy()
    for dy, dx in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        region = np.s_[1+dy:1+dy+h, 1+dx:1+dx+w]
        degree += roads[region]
        complete &= ~unknown[region]
    ends = degree[complete & (degree != 2)].sum()
    return max(1, round(degree[complete].sum() / ends)) if ends else 1


def search_lengths(mask, source, terminals, shifts, hidden, passage):
    north, east, south, west = shifts
    n, e, s, w = (shift(mask) for shift in shifts)
    fork = hidden & ((n & s & (e | w)) | (e & w & (n | s)))
    cross = fork & n & s & e & w
    groups = ((~fork, 1), (fork & ~cross, 1+passage), (cross, 1+2*passage))
    corners = [(a,b,a(mask)&b(mask)) for a in (north,south) for b in (east,west)]
    due = [0] * 101
    due[0] = 1 << source
    seen = 0
    for length, pending in enumerate(due):
        new = pending & mask & ~seen
        seen |= new
        hits = new & terminals
        while hits:
            bit = hits & -hits
            yield bit.bit_length()-1, length
            hits ^= bit
        new &= ~terminals
        for group, delay in groups:
            part = new & group
            if not part or length + delay > 100:
                continue
            onward = north(part) | east(part) | south(part) | west(part)
            for a, b, clear in corners:
                onward |= a(b(part)) & clear
            due[length+delay] |= onward


@lru_cache(maxsize=32)
def fork_curves(memory, target, points):
    masks = corridor_samples(memory, target, corridor_tree)
    if not masks or cell(memory, *target) in "FR":
        return corridor_curves(memory, target, points, corridor_tree)
    h, w = len(memory), len(memory[0])
    board = np.frombuffer("".join(memory).encode(), dtype="S1").reshape(h, w)
    passage = mean_passage(board)
    hidden = pack((board == b"?").ravel())
    shifts, _ = geometry(w, h)
    ids = {y*w+x: (x,y) for x,y in points}
    terminals = sum(1 << i for i in ids)
    curves = {p: np.zeros(101) for p in points}
    for mask in masks:
        for i, length in search_lengths(mask, target[1]*w+target[0], terminals, shifts, hidden, passage):
            curves[ids[i]][length] += 1
    if not any(row.any() for row in curves.values()):
        return corridor_curves(memory, target, points, corridor_tree)
    return {p: row.cumsum()/len(masks) for p,row in curves.items()}


class ForkAllowance(LongCorridors):
    probabilities = staticmethod(fork_curves)
