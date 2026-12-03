"""Exact short-path events for the four services on a public uniform spanning-tree reference."""
from collections import defaultdict
from itertools import product
from math import prod
import numpy as np
from uniform_tree_paths import Forest, Unsupported, traverse


def acyclic(edges, forest):
    parents = {}
    def root(a):
        while a in parents:
            a = parents[a]
        return a
    for edge in edges:
        a, b = map(root, forest.edges[edge])
        if a == b:
            return False
        parents[a] = b
    return True


def events(forest, p, raw, now, old, cap):
    choices = []
    for t, symbol in enumerate(b"FR"):
        sites = [i for i, c in enumerate(raw) if c == symbol]
        if len(sites) != 2 or now[t] <= 0:
            raise Unsupported("requires two marked sites of each type away from the robot")
        bound = max(now[t], old[t]+1 if old[t] is not None else 0)
        for site in sites:
            lower = traverse(forest.optimistic, site)[0][p]
            paths = [None]
            for distance in range(lower, bound+1, 2):
                for move, edges in forest.paths(p, site, distance, cap):
                    paths.append((distance, move, edges))
                    if len(paths)-1 > cap:
                        raise Unsupported("too many paths per site")
            choices.append(paths)
    return choices


def query(raw, w, h, goal, p, prev, now, old, cap=60, combinations=1800):
    forest = Forest(raw, w, h, goal)
    if p not in forest.fixed or prev not in (p, *forest.fixed[p]):
        raise Unsupported("current and previous positions must be connected by a known road")
    choices = events(forest, p, raw, now, old, cap)
    if prod(map(len, choices)) > combinations:
        raise Unsupported("joint path product exceeds limit")
    reverse = (-w,1,w,-1).index(prev-p) if prev != p else None
    sets = {}
    for indices in product(*(range(len(row)) for row in choices)):
        chosen = [row[i] for row,i in zip(choices,indices) if i]
        edges = tuple(sorted({edge for path in chosen for edge in path[2]}))
        if edges not in sets:
            sets[edges] = acyclic(edges, forest)
    ordered = [edges for edges,ok in sets.items() if ok]
    mass = dict(zip(ordered, forest.masses([(0,edges) for edges in ordered])))
    exact = defaultdict(float)
    for indices in product(*(range(len(row)) for row in choices)):
        taken = [(j,choices[j][i]) for j,i in enumerate(indices) if i]
        edges = tuple(sorted({e for _,path in taken for e in path[2]}))
        if edges not in mass:
            continue
        for mask in range(1 << len(taken)):
            pattern = [0]*4
            for k,(j,_) in enumerate(taken):
                if mask & (1 << k):
                    pattern[j] = indices[j]
            sign = (-1)**(len(taken)-mask.bit_count())
            exact[tuple(pattern)] += sign*mass[edges]
    assert min(exact.values()) >= -2e-10 and abs(sum(exact.values())-1) < 2e-9
    result = np.zeros((3,8))
    total = 0.
    fuel_only = np.zeros(8)
    fuel_total = 0.
    for pattern, weight in exact.items():
        if weight < 1e-15:
            continue
        bits = np.zeros((2,8), dtype=bool)
        compatible = True
        for t in range(2):
            paths = [choices[j][pattern[j]] for j in (2*t,2*t+1) if pattern[j]]
            if not paths or min(path[0] for path in paths) != now[t]:
                compatible = False
                break
            if old[t] is not None:
                before = min(d + (0 if reverse is None else -1 if a == reverse else 1) for d,a,_ in paths)
                if before != old[t]:
                    compatible = False
                    break
            for distance, direction, _ in paths:
                if distance == now[t]:
                    bits[t,direction] = True
            if t == 0:
                fuel_total += weight
                fuel_only += weight*bits[0]
        if compatible:
            total += weight
            result[:2] += weight*bits
            result[2] += weight*(bits[0]&bits[1])
    return total, result, fuel_total, fuel_only, [len(row)-1 for row in choices]
