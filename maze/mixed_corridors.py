"""Коридоры сохраняются как гипотеза и при открытых широких участках дороги."""
from functools import lru_cache
from random import Random

import numpy as np

from .corridor_departure import CorridorGates, corridor_curves, corridor_tree
from .pattern_roads import districts, scaffold


class MixedCorridors(CorridorGates):
    @staticmethod
    def probabilities(memory, goal, gates):
        return corridor_curves(memory,goal,gates,corridor_tree,mixed=True)


@lru_cache(maxsize=96)
def district_links(memory, model):
    count, a, b = districts(memory,model)
    links = [[] for _ in range(count)]
    for edge in np.flatnonzero(a != b):
        u,v = a[edge],b[edge]
        links[u].append((v,edge))
        links[v].append((u,edge))
    seen = set()
    roots = []
    for node in range(count):
        if node in seen:
            continue
        roots.append(node)
        seen.add(node)
        stack = [node]
        while stack:
            for q,_ in links[stack.pop()]:
                if q not in seen:
                    seen.add(q)
                    stack.append(q)
    return links,roots


def uniform_tree(memory, model, forced, rng):
    """Алгоритм Уилсона на связных частях с уже закреплёнными проходами."""
    links,roots = district_links(memory,model)
    random = Random(int(rng.integers(2**32)))
    reached = set(roots)
    used = forced.copy()
    for start in range(len(links)):
        point = start
        last = {}
        while point not in reached:
            next_point,edge = random.choice(links[point])
            last[point] = next_point,edge
            point = next_point
        point = start
        while point not in reached:
            reached.add(point)
            point,edge = last[point]
            used[edge] = True
    return used


class UniformCorridors(MixedCorridors):
    @staticmethod
    def probabilities(memory, goal, gates):
        return corridor_curves(memory,goal,gates,uniform_tree,mixed=True)


@lru_cache(maxsize=96)
def center_links(memory, model):
    centers,u,v,_,_,_,_ = scaffold(memory,model)
    links = {p:[] for p in centers}
    for edge,(a,b) in enumerate(zip(u,v)):
        links[a].append((b,edge))
        links[b].append((a,edge))
    return links


def extended_tree(memory, model, forced, rng):
    """Сначала продолжить видимые концы проходов незамкнутыми цепочками."""
    links = center_links(memory,model)
    opened = forced.copy()
    touched = {p for p,row in links.items() if any(forced[e] for _,e in row)}
    tips = [p for p in touched if sum(forced[e] for _,e in links[p]) == 1]
    random = Random(int(rng.integers(2**32)))
    random.shuffle(tips)
    for point in tips:
        while onward := [(q,e) for q,e in links[point] if q not in touched]:
            point,edge = random.choice(onward)
            opened[edge] = True
            touched.add(point)
    return corridor_tree(memory,model,opened,rng)


class ExtendedCorridors(MixedCorridors):
    @staticmethod
    def probabilities(memory, goal, gates):
        return corridor_curves(memory,goal,gates,extended_tree,mixed=True)
