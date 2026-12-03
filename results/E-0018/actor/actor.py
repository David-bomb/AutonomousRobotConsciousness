"""Memory-conditioned move scores and an episodically trained destination choice."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from policy import BlindView, Fields, MOVES, OFFSETS


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.move = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 1))
        self.target = nn.Sequential(nn.Linear(10, 12), nn.Tanh(), nn.Linear(12, 1))


def forward_numpy(layer, data):
    w, b, out_w, out_b = layer
    return (np.tanh(data @ w.T + b) @ out_w.T + out_b).squeeze(-1)


class Actor:
    def __init__(self, network):
        self.move = [p.detach().numpy().copy() for p in network.move.parameters()]
        self.target = [p.detach().numpy().copy() for p in network.target.parameters()]
        self.mode = None
        self.mode_age = 0
        self.serviced = [False, False]
        self.fields = None

    @classmethod
    def load(cls, path=None):
        network = Network()
        network.load_state_dict(torch.load(path or Path(__file__).with_name("frozen.pt"),
                                           map_location="cpu", weights_only=True))
        return cls(network)

    def prepare(self, view):
        if type(view) is not BlindView:
            raise TypeError("Only BlindView is a valid policy input")
        if self.fields is None or self.fields.memory != view.memory:
            self.fields = Fields(view)
        cell = view.window[1][1]
        if cell in ("F", "R"):
            service = 1 if cell == "F" else 2
            self.serviced[service - 1] = True
            if self.mode == service:
                self.mode = None
        return view.position[1] * self.fields.w + view.position[0]

    def target_options(self, view, pos):
        f = self.fields
        goal = f.estimate[0][pos]
        g = goal if np.isfinite(goal) else max(abs(view.dx), abs(view.dy))
        dist = (view.fuel_distance, view.repair_distance)
        options, features, prior = [], [], []
        for k, d in enumerate((g, *dist)):
            if d is None or (k and d == 0):
                continue
            other = dist[2-k] if k else None
            rel = np.log2((g + 1) / (d + 1))
            certainty = np.isfinite(f.known[k][pos])
            options.append(k)
            features.append([k == 0, k == 1, k == 2, rel, np.log2(1 + d) / 5,
                             0 if other is None else np.log2((other + 1) / (d + 1)),
                             certainty, *self.serviced, np.isfinite(f.known[0][pos])])
            if k == 0:
                prior.append(0.)
            elif self.serviced[k-1]:
                prior.append(.35 * rel - 2.)
            else:
                prior.append(rel - .15)
        return np.array(options), np.array(features, np.float32), np.array(prior, np.float32)

    def move_options(self, view, pos, k, neighbors):
        f = self.fields
        actions, dest = neighbors.T
        d = (None, view.fuel_distance, view.repair_distance)[k]
        known = f.known[k]
        proven = bool(k and known[pos] == d)
        path = known if proven else f.estimate[k]
        costs = path[dest]
        finite = np.isfinite(costs)
        gap = np.full(len(dest), 6.)
        if np.any(finite):
            gap[finite] = np.clip(costs[finite] - costs[finite].min(), 0, 6)
        impossible = (f.lower[k][dest] >= d) if k and d is not None else np.zeros(len(dest))
        best_known = np.clip(np.nan_to_num(known[dest] - (d if d is not None else 0),
                                          posinf=6), -2, 6) if k else np.zeros(len(dest))
        x, y = view.position
        delta = OFFSETS[actions]
        reverse = np.zeros(len(dest))
        if view.last_move is not None and view.moved:
            reverse = np.all(delta == -np.array(view.last_move.value), axis=1)
        unknown = []
        for dx, dy in delta:
            nx, ny = x + dx, y + dy
            unknown.append(sum(row[max(0, nx-1):nx+2].count("?")
                               for row in view.memory[max(0, ny-1):ny+2]) / 5)
        const = np.ones(len(dest))
        features = np.stack([gap / 3, impossible, best_known / 6, reverse, unknown,
                             const * proven, const * (k == 0), const * (k == 1),
                             const * (k == 2)], axis=-1).astype(np.float32)
        prior = (-1.6 * gap - 1.8 * impossible - .12 * reverse).astype(np.float32)
        return actions, features, prior

    def step(self, view, *, sample_rng=None, decisions=None):
        pos = self.prepare(view)
        if self.mode is None or self.mode_age >= 8:
            choices, x, prior = self.target_options(view, pos)
            scores = prior + forward_numpy(self.target, x)
            if sample_rng is None:
                choice = int(scores.argmax())
            else:
                prob = np.exp(scores - scores.max())
                choice = int(sample_rng.choice(len(prob), p=prob / prob.sum()))
                if len(choices) > 1:
                    decisions.append((x, prior, choice))
            self.mode = choices[choice]
            self.mode_age = 0
        self.mode_age += 1
        neighbors = np.asarray(self.fields.neighbors(view), dtype=int)
        if len(neighbors) == 0:
            return MOVES[0]
        actions, x, prior = self.move_options(view, pos, self.mode, neighbors)
        return MOVES[actions[np.argmax(prior + forward_numpy(self.move, x))]]

    def choose(self, view):
        return self.step(view)
