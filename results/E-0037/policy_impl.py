"""Memoryless physical action head for antithetic parameter-space exploration."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, BlindView


N_FEATURES = 26


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.head = nn.Linear(N_FEATURES, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, features, prior, actions, weights=None):
        vector = self.head.weight[0] if weights is None else weights
        scores = prior + features @ vector
        commands = torch.arange(8, device=scores.device)
        offered = actions.unsqueeze(-1) == commands
        return torch.where(offered, scores.unsqueeze(-1), -10000.).amax(-2)


class Encoder:
    def __init__(self, guard):
        self.guard = GuardedPolicy(guard)
        self.encode = lru_cache(maxsize=1024)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x, base, _, _ = self.guard.inputs(view)
        control = int(self.guard.net(torch.from_numpy(x), torch.from_numpy(base)).argmax())
        route, original, _ = self.guard.route.encode(view)
        scores = original + self.guard.net.planner.adjust(torch.from_numpy(route)).squeeze(-1).numpy()
        best = scores.max()
        features = np.zeros((4, N_FEATURES), np.float32)
        prior = np.full(4, -10000., np.float32)
        actions = np.full(4, control, np.int64)
        prior[0] = 0.
        sensed = (view.fuel_distance, view.repair_distance)
        readings = [0. if d is None else min(3., d / 16) for d in sensed]
        for kind in range(3):
            slot = kind + 1
            action = int(scores[:, kind].argmax())
            score = scores[action, kind]
            if score < -999.:
                continue
            source = route[action, kind]
            marginal = max(0., float(best - score))
            actions[slot] = action
            prior[slot] = -.30 - .16 * min(8., marginal)
            features[slot] = np.tanh(np.r_[
                1., source, readings, [d is None for d in sensed],
                kind == 1 and not source[4], kind == 2 and not source[5],
                (kind == 1) * readings[0], (kind == 2) * readings[1],
                min(4., marginal), min(3., max(abs(view.dx), abs(view.dy)) / 20.)])
        return torch.from_numpy(features), torch.from_numpy(prior), torch.from_numpy(actions)


class Policy:
    def __init__(self, net):
        self.net = net
        self.encoder = Encoder(net.guard)

    @torch.no_grad()
    def __call__(self, view):
        return MOVES[int(self.net(*self.encoder.encode(view)).argmax())]


def load_policy(weights_path):
    model = Network()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(model.eval())
