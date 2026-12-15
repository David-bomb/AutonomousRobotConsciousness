"""Fit one local road motif to publicly observed cells."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from policy import MOVES, edges


@dataclass(frozen=True)
class Motif:
    kind: str
    axis: int
    frame: int
    score: int
    center2: tuple
    options: tuple  # Each completion is (flat indices forced open, flat indices forced wall).


ROAD = re.compile(r"[.FRB]{4,}")
WALL = re.compile(r"#{4,}")


def support(line, pattern):
    return sum(len(m.group()) for m in pattern.finditer(line))


def candidates(rows, axis, frame, width):
    height, length = len(rows), len(rows[0])

    def index(y, x):
        x, y = x + frame, y + frame
        return x * width + y if axis else y * width + x

    def center(y2, x2):
        return (y2+2*frame, x2+2*frame) if axis else (x2+2*frame, y2+2*frame)

    road_support = [support(s, ROAD) for s in rows]
    wall_support = [support(s, WALL) for s in rows]
    open_symbol = ".BFR"
    for middle in range(height):
        if not road_support[middle]:
            continue
        for direction in (-1, 1):
            for gap1 in range(2, 6):
                first = middle - direction * gap1
                if not 0 <= first < height or not road_support[first]:
                    continue
                known = range(min(first, middle), max(first, middle)+1)
                end_width = min(length, max(1, length//5) + 1)
                ends = (range(end_width), range(length-end_width, length))
                for side in range(2):
                    if not any(all(rows[y][x] in open_symbol for y in known) for x in ends[side]):
                        continue
                    for gap2 in range(2, 6):
                        last = middle + direction * gap2
                        if not 0 <= last < height or not road_support[last]:
                            continue
                        segment = range(min(last,middle), max(last,middle)+1)
                        xs = [x for x in ends[1-side] if all(rows[y][x] != "#" for y in segment)]
                        if xs:
                            options = tuple((tuple(index(y,x) for y in segment), ()) for x in xs)
                            score = road_support[first] + road_support[middle] + road_support[last]
                            yield Motif("terraces", axis, frame, score, center(last+middle, min(xs)+max(xs)), options)

    for line in range(1, height-1):
        if not wall_support[line]:
            continue
        flank = [sum(c in open_symbol for c in rows[j]) for j in (line-1, line+1)]
        if min(flank) < 2:
            continue
        partners = [wall_support[j] for j in range(1, height-1) if 3 <= abs(j-line) <= 7 and wall_support[j]]
        if not partners:
            continue
        known_open = {x for x, c in enumerate(rows[line]) if c in open_symbol}
        options = []
        for x in range(length):
            for span in (1, 2, 3):
                if x+span > length or "#" in rows[line][x:x+span]:
                    continue
                if any(not x <= j < x+span for j in known_open):
                    continue
                gate = tuple(index(line, j) for j in range(x,x+span))
                wall = tuple(index(line,j) for j in range(length) if not x <= j < x+span)
                options.append((gate,wall))
        if options:
            yield Motif("baffles", axis, frame, wall_support[line]+max(partners),
                        center(2*line,length-1),tuple(options))


@lru_cache(maxsize=24)
def fit(memory, goal):
    rows = list(memory)
    gx, gy = goal
    rows[gy] = rows[gy][:gx] + "B" + rows[gy][gx+1:]
    motifs = []
    for frame in (0, 1):
        if frame:
            rim = rows[0]+rows[-1]+"".join(r[0]+r[-1] for r in rows)
            if min(len(rows), len(rows[0])) <= 2 or any(c not in "#?" for c in rim):
                continue
        inner = [s[1:-1] for s in rows[1:-1]] if frame else rows
        for axis in (0,1):
            oriented = list(map("".join,zip(*inner))) if axis else inner
            motifs.extend(candidates(oriented,axis,frame,len(rows[0])))
    if not motifs:
        return ()
    best = max(m.score for m in motifs)
    winners = [m for m in motifs if m.score == best]
    if len({(m.kind,m.axis) for m in winners}) > 1:
        return ()
    return tuple(winners)


def select(motifs, pos):
    return min(motifs, key=lambda m: (max(abs(a-2*b) for a,b in zip(m.center2,pos)),
                                     m.center2, m.frame, m.options))


@lru_cache(maxsize=16)
def shifts(h,w):
    return np.array([int.from_bytes(hashlib.sha256(f"57001/{x}/{y}".encode("ascii")).digest()[:8],"big")%8
                     for y in range(h) for x in range(w)],dtype=int)


def completions(memory, goal, motif, independent):
    h,w = len(memory),len(memory[0])
    cells = np.frombuffer("".join(memory).encode("ascii"),np.uint8)
    unknown = cells == ord("?")
    unknown[goal[1]*w+goal[0]] = False
    cost = np.where(cells == ord("#"), np.inf, np.where(unknown,2.,1.))
    fields = np.tile(cost,(8,1))
    for k in range(8):
        roads,walls = motif.options[(2*k+1)*len(motif.options)//16]
        fields[k,list(roads)] = 1.
        fields[k,list(walls)] = 12.
    # A proposed outer wall has the same cost as any other predicted wall.
    if motif.frame:
        fields.reshape(8,h,w)[:,[0,-1],:] = 12.
        fields.reshape(8,h,w)[:,:,[0,-1]] = 12.
    fields[:,~unknown] = cost[~unknown]
    if independent:
        fields = fields[(np.arange(8)[:,None]+shifts(h,w))%8,np.arange(h*w)[None,:]]
    return fields


@lru_cache(maxsize=16)
def paths(memory, goal, motif, independent):
    h,w = len(memory),len(memory[0])
    fields = completions(memory,goal,motif,independent)
    src,dst,c1,c2 = edges(h,w)
    diag = (src != c1) & (src != c2)
    result = []
    for field in fields:
        # Reverse the directed edges to measure cost to B; entry cost belongs to destination.
        weight = np.where(diag,np.maximum(np.maximum(field[c1],field[c2]),field[dst]),field[dst])
        mask = np.isfinite(weight) & np.isfinite(field[src])
        graph = csr_matrix((weight[mask],(dst[mask],src[mask])),shape=(w*h,w*h))
        result.append(dijkstra(graph,indices=goal[1]*w+goal[0]))
    return fields,np.stack(result)


def first_costs(view, goal, motif, independent):
    h,w = len(view.memory),len(view.memory[0])
    fields,dists = paths(view.memory,goal,motif,independent)
    x,y = view.position
    table = np.full((8,8),12.*h*w)
    legal = np.zeros(8,bool)
    for a,move in enumerate(MOVES):
        dx,dy = move.value
        if "#" in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1]):
            continue
        legal[a] = True
        end = (y+dy)*w+x+dx
        step = fields[:,end]
        if dx and dy:
            step = np.maximum(step,np.maximum(fields[:,y*w+x+dx],fields[:,(y+dy)*w+x]))
        table[:,a] = np.minimum(12.*h*w, step+dists[:,end])
    return table,legal
