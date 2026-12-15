"""Stateless route enumeration from the current BlindView. No simulator imports."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

from policy import BlindView, MOVES, OFFSETS, edges


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(nn.Linear(15, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, features, prior):
        # Select a route only within the current step. The output is eight physical logits.
        return (prior + self.adjust(features).squeeze(-1)).amax(dim=-1)


def geometry(memory, goal):
    height, width = len(memory), len(memory[0])
    cells = np.frombuffer("".join(memory).encode("ascii"), dtype=np.uint8)
    unknown, wall = cells == ord("?"), cells == ord("#")
    fuel, repair = np.flatnonzero(cells == ord("F")), np.flatnonzero(cells == ord("R"))
    sites = np.r_[goal, fuel, repair]
    kinds = np.repeat([0, 1, 2], [1, len(fuel), len(repair)])
    start, end, side1, side2 = edges(height, width)
    allow = ~(wall[start] | wall[end] | wall[side1] | wall[side2])
    speculative = unknown[start] | unknown[end] | unknown[side1] | unknown[side2]
    known = allow & ~speculative
    diag = (start != side1) & (start != side2)
    wall_fraction = wall.sum() / max(1, (~unknown).sum())
    weights = 1.0 + speculative * (0.32 + wall_fraction * (0.85 + 1.4 * diag))
    shape = (len(cells), len(cells))
    graph = csr_matrix((weights[allow], (start[allow], end[allow])), shape=shape)
    dist = np.minimum(dijkstra(graph, indices=sites), 1e4)
    known_graph = csr_matrix((np.ones(known.sum()), (start[known], end[known])), shape=shape)
    observed = np.minimum(dijkstra(known_graph, indices=sites, unweighted=True), 1e4)

    # A previous observation centre requires a free cell and a fully revealed 3x3.
    # F/R are premarked, hence do not themselves witness a visit.
    footprint = np.ones((3, 3), np.uint8)
    unfound = ndimage.convolve(unknown.reshape(height, width).astype(np.uint8),
                               footprint, mode="constant", cval=0)
    centers = (~wall & ~unknown).reshape(height, width) & (unfound == 0)
    ncenters = ndimage.convolve(centers.astype(np.uint8), footprint, mode="constant")
    evidence = (~unknown & (cells != ord("F")) & (cells != ord("R"))).reshape(height, width)
    forced = centers & ndimage.maximum_filter((ncenters == 1) & evidence, size=3, mode="constant")
    seen = np.zeros(3)
    for kind in (1, 2):
        group = sites[kinds == kind]
        if group.size:
            seen[kind] = 1.0 if forced.ravel()[group].any() else 0.87 * centers.ravel()[group].any()

    options = [(0, 0)] + [(i, 0) for i in range(1, len(sites))]
    options += [(i, j) for i in range(1, len(sites)) for j in range(1, len(sites))
                if kinds[i] != kinds[j]]
    first, second = np.asarray(options).T
    return dist, observed, sites, kinds, seen, first, second


class RouteEncoder:
    def __init__(self, *, single=False):
        self.single = single
        # Pure memoization. Equal snapshots produce equal arrays in fresh encoders.
        self.geometry = lru_cache(maxsize=3)(geometry)
        self.encode = lru_cache(maxsize=96)(self._encode)

    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x, y = view.position
        width = len(view.memory[0])
        pos = y * width + x
        goal = (y + view.dy) * width + x + view.dx
        dist, observed, sites, kinds, evidence, first, second = self.geometry(view.memory, goal)
        seen = evidence.copy()
        readings = [None, view.fuel_distance, view.repair_distance]
        for k in (1, 2):
            if readings[k] is None or readings[k] == 0:
                seen[k] = 1.0
        if view.moved and view.last_move is not None:
            lx, ly = view.last_move.value
            previous = view.memory[y-ly][x-lx]
            if previous in "FR":
                seen["FR".index(previous)+1] = 1.0
        available = np.array([True, readings[1] is not None, readings[2] is not None])
        active = (first == 0) | ((sites[first] != pos) & available[kinds[first]])
        active &= (second == 0) | (available[kinds[second]] & (not self.single))
        first, second = first[active], second[active]
        k1, k2 = kinds[first], kinds[second]
        initial = dist[first, pos].copy()
        tail1 = dist[first, sites[second]]
        tail2 = dist[second, goal]
        total = initial + tail1 + tail2
        # Visiting a nearer station sooner competes with length until B.
        delays = [np.where(k1 == k, initial, np.where(k2 == k, initial+tail1, total))
                  for k in (1, 2)]
        risk = (1.0-seen[1])*delays[0] + (1.0-seen[2])*delays[1]
        cost = total + 1.65 * risk
        relative = cost-cost.min()
        # Within each class retain the least costly route for each physical action.
        actions, dest = [], []
        for index, (dx, dy) in enumerate(OFFSETS):
            if "#" not in (view.window[1+dy][1+dx], view.window[1][1+dx], view.window[1+dy][1]):
                actions.append(index)
                dest.append(pos + dy*width + dx)
        features = np.zeros((8, 3, 15), np.float32)
        prior = np.full((8, 3), -1e4, np.float32)
        times = np.zeros((8, 3, 4), np.float32)
        if not dest:
            prior[0, 0] = 0.
            return features, prior, times
        dest = np.asarray(dest)
        onward = dist[first[:, None], dest]
        for k in (1, 2):
            if readings[k] is None:
                continue
            certified = (k1 == k) & (observed[first, pos] == readings[k])
            onward[certified] = observed[first[certified, None], dest]
        gap = np.minimum(8., onward - onward.min(axis=1, keepdims=True))
        cost_score = -0.18 * relative[:, None] - 2.4 * gap
        for ai, action in enumerate(actions):
            dx, dy = OFFSETS[action]
            reverse = view.moved and view.last_move is not None and view.last_move.value == (-dx, -dy)
            nx, ny = x+dx, y+dy
            reveal = sum(row[max(0, nx-1):nx+2].count("?") for row in view.memory[max(0, ny-1):ny+2])/5.
            for k in (0, 1, 2):
                choices = np.flatnonzero(k1 == k)
                if not choices.size:
                    continue
                i = choices[cost_score[choices, ai].argmax()]
                first_step = 1. + onward[i, ai] - initial[i]
                delays_after_move = [max(1., delay[i] + first_step) for delay in delays]
                for index, symbol in enumerate("FR"):
                    if dest[ai] == goal or view.window[1+dy][1+dx] == symbol:
                        delays_after_move[index] = 1.
                times[action, k] = (*delays_after_move,
                                    delays[0][i]*(1.-seen[1]), delays[1][i]*(1.-seen[2]))
                prior[action, k] = cost_score[i, ai] - 0.12*bool(reverse) + 0.02*reveal
                features[action, k] = (k==0, k==1, k==2, k2[i]!=0, seen[1], seen[2],
                    min(3., relative[i]/10), min(3., (total[i]-dist[0,pos])/10),
                    min(3., delays[0][i]/16), min(3., delays[1][i]/16),
                    min(3., initial[i]/12), gap[i,ai]/2, bool(reverse), reveal,
                    float(k != 0 and observed[first[i],pos] == readings[k]))
        return features, prior, times


class Policy:
    def __init__(self, net, *, single=False):
        self.encoder = RouteEncoder(single=single)
        self.net = net

    @torch.no_grad()
    def __call__(self, view):
        features, prior, _ = self.encoder.encode(view)
        logits = self.net(torch.from_numpy(features), torch.from_numpy(prior))
        return MOVES[int(logits.argmax())]


def load_policy(weights_path):
    net = Network()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())
