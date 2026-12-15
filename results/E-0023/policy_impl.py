"""Stateless move distribution and its separate, reproducible external sampler."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018")]
from policy import MOVES, OFFSETS, BlindView, edges
itinerary = import_module("results.E-0020.itinerary.policy_impl")

PRIMARY_SEED = 230301
BASE = ROOT / "results/E-0020/itinerary/runs/I02/frozen.pt"
BASE_SHA = "2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"


def frontier_field(memory):
    """Distances on revealed roads to a cell whose observation would reveal more."""
    h, w = len(memory), len(memory[0])
    cells = np.frombuffer("".join(memory).encode("ascii"), np.uint8)
    unknown = cells == ord("?")
    road = ~(unknown | (cells == ord("#")))
    adjacent = ndimage.maximum_filter(unknown.reshape(h, w), size=3, mode="constant", cval=0).ravel()
    targets = np.flatnonzero(road & adjacent)
    if not len(targets):
        return np.full(len(cells), np.inf)
    start, end, side1, side2 = edges(h, w)
    keep = road[start] & road[end] & road[side1] & road[side2]
    graph = csr_matrix((np.ones(int(keep.sum())), (start[keep], end[keep])),
                       shape=(len(cells), len(cells)))
    return dijkstra(graph, indices=targets, min_only=True, unweighted=True)


GATE_SIZE = 8
MOVE_SIZE = 12


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = itinerary.Network().requires_grad_(False)
        self.gate = nn.Sequential(nn.Linear(GATE_SIZE, 8), nn.Tanh(), nn.Linear(8, 1))
        self.alternatives = nn.Sequential(nn.Linear(MOVE_SIZE, 8), nn.Tanh(), nn.Linear(8, 1))
        for layer in (self.gate[-1], self.alternatives[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, gate, moves, legal, best):
        # best is the exact CPU argmax of the frozen I02, in the physical Move ordering.
        favorite = nn.functional.one_hot(best.long(), num_classes=8).bool()
        alternatives = legal.bool() & ~favorite
        gate_logit = -2.6 + 3.1*gate[:, 0] + 1.5*gate[:, 1] + gate[:, 2] + self.gate(gate).squeeze(-1)
        epsilon = (.005 + .48*gate_logit.sigmoid()) * alternatives.any(-1)
        alt_scores = (moves[:, :, 0] * (6/1.4) + .9*moves[:, :, 1] + .3*moves[:, :, 2]
                      + .4*moves[:, :, 3] - .75*moves[:, :, 4] + self.alternatives(moves).squeeze(-1))
        alt_probs = alt_scores.masked_fill(~alternatives, -1.e8).softmax(-1)
        return (1-epsilon[:, None])*favorite + epsilon[:, None]*alt_probs


class Encoder:
    def __init__(self, base):
        self.base = base.cpu().eval()
        self.route = itinerary.RouteEncoder()
        self.frontiers = lru_cache(maxsize=3)(frontier_field)
        self.encode = lru_cache(maxsize=128)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        route, prior = self.route.encode(view)
        values = (torch.from_numpy(prior) + self.base.adjust(torch.from_numpy(route)).squeeze(-1)).numpy()
        logits = values.max(axis=-1)
        best = int(logits.argmax())
        x, y = view.position
        h, w = len(view.memory), len(view.memory[0])
        pos = y*w+x
        legal = np.array([0 <= x+dx < w and 0 <= y+dy < h
                          and "#" not in (view.window[1+dy][1+dx], view.window[1+dy][1], view.window[1][1+dx])
                          for dx,dy in OFFSETS])
        if not legal.any():
            legal[best] = True
        if not legal[best]:
            raise ValueError("I02 argmax is not a legal move")
        others = legal.copy()
        others[best] = False
        gap = logits[best]-logits[others].max() if others.any() else 32.
        close = lambda d: 0. if d is None else 1./(1.+d)
        f, r = close(view.fuel_distance), close(view.repair_distance)
        last = np.array(view.last_move.value if view.moved and view.last_move is not None else (0,0))
        front = self.frontiers(view.memory)
        features = np.zeros((8, MOVE_SIZE), np.float32)
        for a in np.flatnonzero(legal):
            dx, dy = OFFSETS[a]
            nx, ny = x+dx, y+dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            next_dist = front[ny*w+nx]
            advance = float(np.clip(front[pos]-next_dist,-1,1)) if np.isfinite(front[pos]) and np.isfinite(next_dist) else 0.
            unknown = sum(row[max(0,nx-1):nx+2].count("?") for row in view.memory[max(0,ny-1):ny+2]) / 5.
            kind = values[a].argmax()
            features[a] = (max(-6., float(logits[a]-logits[best]))/6, advance, unknown,
                           np.array_equal(OFFSETS[a], last), np.array_equal(OFFSETS[a], -last),
                           kind == 0, kind == 1, kind == 2, f, r, legal.sum()/8., np.exp(-gap))
        gate = np.array([features[best,4],np.exp(-gap),features[best,2]==0,
                         legal.sum()/8.,f,r,features[best,1],features[best,5]], np.float32)
        return gate, features, legal, np.int64(best)


def batch_inputs(encoded, device):
    return [torch.as_tensor(np.stack(v), device=device) for v in zip(*encoded)]


def normalize(p):
    p = np.asarray(p, np.float64)
    return p / p.sum()


def from_uniform(probabilities, u):
    if not (0 <= u < 1):
        raise ValueError("Expected one uniform in [0,1)")
    p = normalize(probabilities)
    index = int(np.searchsorted(np.cumsum(p), u, side="right"))
    return int(np.flatnonzero(p)[-1]) if index == len(p) else index


class Distribution:
    def __init__(self, net):
        self.net = net.cpu().eval()
        self.encoder = Encoder(self.net.base)
        self.probabilities = lru_cache(maxsize=128)(self._probabilities)

    @torch.no_grad()
    def _probabilities(self, view):
        return tuple(normalize(self.net(*batch_inputs([self.encoder.encode(view)], "cpu"))[0].numpy()))


class ExternalSampler:
    def __init__(self, seed):
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def sample(self, probabilities):
        return from_uniform(probabilities, self.rng.random())


class SampledPolicy:
    def __init__(self, distribution, seed):
        self.distribution, self.sampler = distribution, ExternalSampler(seed)

    def __call__(self, view):
        return MOVES[self.sampler.sample(self.distribution.probabilities(view))]


def load_distribution(weights_path):
    net = Network()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Distribution(net)


def load_policy(weights_path):
    return SampledPolicy(load_distribution(weights_path), PRIMARY_SEED)
