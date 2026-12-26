"""Stateless BlindView policy. All map-dependent arrays live for one decision."""
from dataclasses import fields
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
legacy = import_module("results.E-0018.policy")
BlindView, MOVES, OFFSETS, edges = legacy.BlindView, legacy.MOVES, legacy.OFFSETS, legacy.edges
VIEW_FIELDS = tuple(f.name for f in fields(BlindView))
FEATURES = ("goal", "fuel", "repair", "relative_goal", "relative_other", "detour",
            "proven_service", "full_window", "other_proven", "known_route", "length",
            "route_gap", "reverse", "new_cells", "goal_progress", "inertia")


class Network(nn.Module):
    """A common MLP plus a trainable affine score for every (destination, move)."""

    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(len(FEATURES), 1, bias=False)
        self.hidden = nn.Linear(len(FEATURES), 8)
        self.output = nn.Linear(8, 1, bias=False)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.output.weight)

    def forward(self, x):
        return (self.affine(x) + self.output(torch.tanh(self.hidden(x)))).squeeze(-1)


def service_evidence(cells, view):
    """Exact witnesses are separated from the soft complete-window observation."""
    unknown = cells == ord("?")
    fuel, repair = cells == ord("F"), cells == ord("R")
    ordinary = ~(unknown | fuel | repair)
    complete = minimum_filter(~unknown, size=3, mode="constant", cval=1)
    centers = complete & (cells != ord("#"))
    x, y = view.position
    px, py = x, y
    if view.moved and view.last_move is not None:
        dx, dy = view.last_move.value
        px, py = x - dx, y - dy
    proof, soft = [], []
    for sites in (fuel, repair):
        full = bool(np.any(complete & sites))
        soft.append(full)
        if sites[y, x] or sites[py, px]:
            proof.append(True)
        elif full:
            cover = maximum_filter(centers & ~sites, size=3, mode="constant", cval=0)
            proof.append(bool(np.any(ordinary & ~cover)))
        else:
            proof.append(False)
    return proof, soft


def prepare(view, *, ablate=False):
    if type(view).__name__ != "BlindView" or tuple(f.name for f in fields(view)) != VIEW_FIELDS:
        raise TypeError("Expected the nine-field E-0018 BlindView")
    h, w = len(view.memory), len(view.memory[0])
    cells = np.frombuffer("".join(view.memory).encode("ascii"), np.uint8)
    x, y = view.position
    pos = y * w + x
    goal = (y + view.dy) * w + x + view.dx
    sites = ([goal], np.flatnonzero(cells == ord("F")), np.flatnonzero(cells == ord("R")))
    proof, soft = service_evidence(cells.reshape(h, w), view)
    info = tuple(proof)
    if ablate:
        proof, soft = [False, False], [False, False]

    starts, ends, side1, side2 = edges(h, w)
    wall = cells == ord("#")
    open_edges = ~(wall[starts] | wall[ends] | wall[side1] | wall[side2])
    unknown = cells == ord("?")
    speculative = (unknown[starts] | unknown[ends] | unknown[side1] | unknown[side2])[open_edges]
    starts, ends = starts[open_edges], ends[open_edges]
    n = len(cells)
    predicted = csr_matrix((1. + 0.8 * speculative, (starts, ends)), shape=(n, n))
    certain = ~speculative
    known = csr_matrix((np.ones(certain.sum()), (starts[certain], ends[certain])), shape=(n, n))
    out = (starts != pos) & (ends != pos)
    no_return = csr_matrix((np.ones(out.sum()), (starts[out], ends[out])), shape=(n, n))
    legal = [i for i, (dx, dy) in enumerate(OFFSETS)
             if 0 <= x + dx < w and 0 <= y + dy < h
             and view.window[1 + dy][1 + dx] not in "#?"
             and view.window[1][1 + dx] not in "#?" and view.window[1 + dy][1] not in "#?"]
    features = np.zeros((3, 8, len(FEATURES)), np.float32)
    prior = np.full((3, 8), -1.e6, np.float32)
    if not legal:
        prior[0, 0] = 0.
        return features, prior, info
    actions = np.array(legal)
    delta = OFFSETS[actions]
    dest = pos + delta[:, 1] * w + delta[:, 0]
    prev = np.array(view.last_move.value) if view.last_move and view.moved else (0, 0)
    reverse = (delta == -np.asarray(prev)).all(axis=1)
    inertia = (delta == prev).all(axis=1)
    new_cells = np.array([sum(row[max(0, nx-1):nx+2].count("?")
                              for row in view.memory[max(0, ny-1):ny+2]) / 5.
                          for nx, ny in delta + (x, y)])

    goal_field = dijkstra(predicted, indices=goal)
    goal_length = goal_field[pos]
    if not np.isfinite(goal_length):
        raise ValueError("The goal is disconnected even in the optimistic memory")
    goal_progress = np.clip(goal_length - goal_field[dest], -2., 2.)
    distances = (goal_length, view.fuel_distance, view.repair_distance)
    for k, distance in enumerate(distances):
        if distance is None or distance == 0 or len(sites[k]) == 0:
            continue
        detour = relative = relative_other = 0.
        other_proven = proven = full = exact = False
        possible = np.ones(len(dest), bool)
        route = goal_field
        if k:
            d_known = dijkstra(known, indices=sites[k], min_only=True, unweighted=True)
            exact = d_known[pos] == distance
            matrix = known if exact else predicted
            route, _, nearest = dijkstra(matrix, indices=sites[k], min_only=True,
                                         return_predecessors=True)
            if not np.isfinite(route[pos]):
                continue
            if exact:
                possible = d_known[dest] == distance - 1
            elif len(dest) > 1:
                optimistic = dijkstra(no_return, indices=sites[k], min_only=True, unweighted=True)
                possible = optimistic[dest] <= distance - 1
            relative = np.clip(np.log2((1 + goal_length) / (1 + distance)), -4., 5.)
            other = distances[3-k]
            relative_other = (np.clip(np.log2((1 + other) / (1 + distance)), -4., 4.)
                              if other is not None else 0.)
            detour = np.clip((route[pos] + goal_field[nearest[pos]] - goal_length)
                             / max(4., goal_length), 0., 4.)
            proven, full, other_proven = proof[k-1], soft[k-1], proof[2-k]
        if not possible.any():
            continue
        gap = np.clip(route[dest] - route[dest[possible]].min(), -4., 8.)
        gap = np.nan_to_num(gap, posinf=8.)
        # A proven service refills to 100. A complete window by itself is ambiguous.
        priority = (1.25 * relative + .37 * relative_other - .78 * detour
                    - 8.0 * proven - 2.45 * (full and not proven) - .13) if k else 0.
        base = priority - 1.6 * gap - .065 * reverse + .018 * new_cells + .005 * inertia
        prior[k, actions[possible]] = base[possible]
        rows = np.broadcast_arrays(k == 0, k == 1, k == 2, relative, relative_other, detour,
                                   proven, full, other_proven, exact, np.log2(1 + distance) / 5,
                                   gap / 2., reverse, new_cells, goal_progress, inertia)
        features[k, actions] = np.stack(rows, axis=1)
    return features, prior, info


class Policy:
    def __init__(self, network, *, ablate=False):
        self.network = network.cpu().eval()
        self.ablate = ablate

    @torch.inference_mode()
    def logits(self, view):
        features, prior, proof = prepare(view, ablate=self.ablate)
        scores = prior + self.network(torch.from_numpy(features)).numpy()
        return np.max(scores, axis=0), proof

    def __call__(self, view):
        logits, _ = self.logits(view)
        return MOVES[int(logits.argmax())]


def load_policy(weights_path):
    net = Network()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net)
