"""Согласовать с измерениями целые коридоры при разном числе дополнительных проходов."""
from functools import lru_cache

import numpy as np

from .alternate_gates import CoversEachExit
from .corridor_departure import corridor_tree
from .mixed_corridors import MixedCorridors
from .pattern_roads import depth_tree, patterns, scaffold
from .threshold_approach import NearestThreshold, opening_ranks


@lru_cache(maxsize=32)
def corridor_ranks(memory, goal):
    ranks = opening_ranks(memory,goal).copy()
    board,models,weights = patterns(memory,goal)
    width = len(memory[0])
    rng = np.random.default_rng(42)
    for trial in ranks:
        model = models[rng.choice(len(models),p=weights)]
        if model is None:
            continue
        centers,_,_,doors,forced,_,_ = scaffold(memory,model)
        tree = (corridor_tree if rng.random()<.5 else depth_tree)(memory,model,forced,rng)
        activation = np.full(board.size,65535,dtype=np.uint16)
        activation[centers] = 0
        for i,threshold in enumerate(rng.integers(1,65535,size=len(doors))):
            activation[doors[i]] = 0 if tree[i] else threshold
        activation[board!=b"?"] = 0
        activation[board==b"#"] = 65535
        activation[goal[1]*width+goal[0]] = 0
        trial[1:-1,1:-1] = activation.reshape(len(memory),width)
    return ranks


class RoadThreshold(NearestThreshold):
    ranker = staticmethod(corridor_ranks)


class GuardedRoadThreshold(CoversEachExit, MixedCorridors, RoadThreshold):
    """Сохранять универсальный подход при выборе между путями измеренной длины."""
