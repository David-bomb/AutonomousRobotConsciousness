"""A probability over service addresses induces a distribution on actual moves."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from policy import BlindView, MOVES, OFFSETS
import service_expert


def action_mass(scores, commands, mode):
    # Padding is removed by the encoder. Different addresses can suggest the same move.
    prob = scores.softmax(-1)
    zeros = scores.new_zeros((*scores.shape[:-1], 8))
    if mode == "SUM":
        return zeros.scatter_add(-1, commands, prob)
    if mode != "MAX":
        raise ValueError(mode)
    top = zeros.scatter_reduce(-1, commands, prob, "amax")
    return top / top.sum(-1, keepdim=True)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = service_expert.Network().requires_grad_(False)
        self.delta = nn.Sequential(nn.Linear(36, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer("temperature", torch.tensor(1.))
        self.register_buffer("base_mass", torch.tensor(0.))
        self.register_buffer("max_mode", torch.tensor(False))

    def forward(self, x, rank, commands, base):
        score = (rank + 2 * self.delta(x).squeeze(-1).tanh()) / self.temperature
        mass = action_mass(score, commands, "MAX" if self.max_mode.item() else "SUM")
        base_action = torch.nn.functional.one_hot(base, 8).to(mass.dtype)
        return (1 - self.base_mass) * mass + self.base_mass * base_action


class Encoder:
    def __init__(self, source):
        self.source = source.cpu().eval()
        self.old = service_expert.Encoder(source)
        self.old.guard.inputs = lru_cache(maxsize=32)(self.old.guard.inputs)
        self.encode = lru_cache(maxsize=64)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x, kinds, valid, sites, _, distances, observed = service_expert.site_features(view)
        rank = self.source.ranker(*map(torch.from_numpy, (x, kinds, valid))).numpy()
        old_context, old_prior, old_actions = self.old.encode(view)
        base = int(self.source(*map(torch.from_numpy, (old_context, old_prior, old_actions))).argmax())
        # Both proposal columns of E41 start with the actual G05 command.
        g05 = int(old_actions[0])
        official = self.old.guard.inputs(view)[3]
        px, py = view.position
        width = len(view.memory[0])
        pos = py * width + px
        legal = np.array([a for a, (dx, dy) in enumerate(OFFSETS)
                          if "#" not in (view.window[1 + dy][1 + dx], view.window[1][1 + dx],
                                         view.window[1 + dy][1])], dtype=np.int64)
        sites = sites[valid]
        commands = np.full(len(sites), base, dtype=np.int64)
        if len(legal):
            destinations = pos + OFFSETS[legal, 0] + width * OFFSETS[legal, 1]
            use_known = observed[valid, pos] < 9999
            costs = np.where(use_known[:, None], observed[valid][:, destinations],
                             distances[valid][:, destinations])
            best = costs.argmin(axis=1)
            reachable = costs[np.arange(len(sites)), best] < 9999
            commands[reachable] = legal[best[reachable]]
            commands[sites == official] = g05
        return x[valid], rank[valid], commands, base, sites


def tensors(encoded, device="cpu"):
    x, rank, commands, base = encoded[:4]
    return (torch.as_tensor(x, device=device), torch.as_tensor(rank, device=device),
            torch.as_tensor(commands, device=device), torch.tensor(base, dtype=torch.long, device=device))


class Policy:
    def __init__(self, model):
        self.net = model.cpu().eval()
        self.encoder = Encoder(model.source)

    @torch.no_grad()
    def __call__(self, view):
        return MOVES[int(self.net(*tensors(self.encoder.encode(view))).argmax())]


def load_policy(weights_path):
    model = Model()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(model)
