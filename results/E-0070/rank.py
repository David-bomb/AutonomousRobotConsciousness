"""Integer distance on an exact quotient of the nine incoming-heading states."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from policy import MOVES, OFFSETS, edges


class Field:
    def __init__(self, memory, goal, penalty=8):
        height, width = len(memory), len(memory[0])
        self.width = width
        self.goal = goal
        grid = np.frombuffer("".join(memory).encode("ascii"), np.uint8)
        service = (grid == ord("F")) | (grid == ord("R"))
        self.service = service
        road = (grid != ord("#")) & (grid != ord("?"))
        unknown = (grid == ord("?")).reshape(height, width)
        self.reveal = maximum_filter(unknown, size=3, mode="constant", cval=False).ravel()
        p, q, side_x, side_y = edges(height, width)
        valid = road[p] & road[q] & road[side_x] & road[side_y]
        p, q = p[valid], q[valid]
        # Directions are recovered in two coordinates, including one-column maps.
        offsets = {(int(dx), int(dy)): i for i,(dx,dy) in enumerate(OFFSETS)}
        direction = np.empty(len(p), dtype=np.intp)
        dx, dy = q % width - p % width, q // width - p // width
        for delta, index in offsets.items():
            direction[(dx == delta[0]) & (dy == delta[1])] = index
        self.dest = np.full((len(grid), 8), -1, np.int32)
        self.dest[p, direction] = q
        self.from_station = np.zeros_like(self.dest, dtype=bool)
        self.from_station[q, direction] = service[p]
        near = self.from_station.any(1)

        # The cost and every successor depend on h only through this Boolean.
        # Class 1 is reachable precisely when a certified predecessor is a service.
        sink = 2 * len(grid)
        terminals = np.flatnonzero(road & (self.reveal | (np.arange(len(grid)) == goal)))
        terminal_price = np.where(terminals == goal, 1, 5 + np.maximum(
            abs(terminals % width - goal % width), abs(terminals // width - goal // width)))
        next_state = 2*q + service[p]
        unserved_price = 1 + penalty * (near[p] & ~service[p] & ~service[q])
        src = np.concatenate((2*p, 2*p+1, 2*terminals, 2*terminals+1))
        dst = np.concatenate((next_state, next_state, np.full(2*len(terminals), sink)))
        price = np.concatenate((unserved_price, np.ones(len(p)), terminal_price, terminal_price))
        reverse = csr_matrix((price, (dst, src)), shape=(sink+1, sink+1))
        self.distance = dijkstra(reverse, directed=True, indices=sink)[:-1].reshape(-1, 2)
        self.cell = np.minimum(self.distance[:,0], np.where(near, self.distance[:,1], np.inf))

    def at(self, pos, incoming):
        state = int(incoming is not None and self.from_station[pos, incoming])
        return self.distance[pos, state]

    def options(self, pos, incoming, mode):
        dest = self.dest[pos]
        legal = dest >= 0
        q = np.maximum(0, dest)
        current = self.at(pos, incoming) if mode != "C" else self.cell[pos]
        after = self.distance[q, int(self.service[pos])] if mode != "C" else self.cell[q]
        direct = legal & ((q == self.goal) | self.reveal[q])
        descent = legal & np.isfinite(after) & (after < current)
        certified = direct | (np.isfinite(current) & descent)
        fallback = not certified.any()
        allowed = legal if mode == "U" or fallback else certified
        return allowed, legal, direct, current, after, fallback


@lru_cache(maxsize=3)
def field(memory, goal):
    return Field(memory, goal)


def locate(view):
    x,y = view.position
    width = len(view.memory[0])
    pos = y*width+x
    goal = (y+view.dy)*width+x+view.dx
    incoming = MOVES.index(view.last_move) if view.moved and view.last_move is not None else None
    return field(view.memory, goal), pos, incoming
