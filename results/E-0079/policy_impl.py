"""E79. Two separately parameterized physical policies and a stationary public selector."""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "results/E-0018"), str(ROOT)]
import numpy as np
import torch
from torch import nn
import service_expert
from policy import BlindView, MOVES


class Member(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(11, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, first):
        anchor = torch.full_like(features[..., -1], -.35) if first else .35 * features[..., -1]
        return anchor + 2. * self.net(features).squeeze(-1).tanh()


class Portfolio(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = service_expert.Network().requires_grad_(False)
        self.members = nn.ModuleList([Member(), Member()])
        self.router = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)


class PublicEncoder:
    def __init__(self, source):
        self.source = source.cpu().eval()
        self.original = service_expert.Encoder(source)
        self.encode = lru_cache(maxsize=384)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        ctx, prior, acts = self.original.encode(view)
        a, b = map(int, acts)
        if a == b:
            return a, b, None
        original = int(self.source(*(torch.from_numpy(v) for v in (ctx, prior, acts))).argmax())
        features = np.concatenate((ctx, np.array([1. if original == b else -1.], dtype=np.float32)))
        return a, b, features


@lru_cache(maxsize=256)
def station_features(memory, goal):
    height, width = len(memory), len(memory[0])
    x, y = goal
    sx, sy = max(1, width - 1), max(1, height - 1)
    scale = max(sx, sy)
    data = [width / 50., height / 50., x / sx, y / sy]
    cells = np.frombuffer("".join(memory).encode("ascii"), dtype=np.uint8)
    for symbol in "FR":
        locations = np.flatnonzero(cells == ord(symbol))
        if not len(locations):
            data.extend([0.] * 6)
            continue
        yy, xx = np.divmod(locations, width)
        distances = np.maximum(abs(xx - x), abs(yy - y)) / scale
        data.extend((np.log1p(len(locations)), distances.min(), distances.mean(), distances.max(),
                     xx.mean() / sx, yy.mean() / sy))
    return np.array(data, dtype=np.float32)


def routing_features(view):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    x, y = view.position
    return station_features(view.memory, (x + view.dx, y + view.dy))


class Policy:
    def __init__(self, model):
        self.model = model.cpu().eval()
        self.encoder = PublicEncoder(model.source)

    @torch.inference_mode()
    def __call__(self, view):
        member = int(self.model.router(torch.from_numpy(routing_features(view))).item() > 0)
        a, b, features = self.encoder.encode(view)
        if features is None:
            return MOVES[a]
        logit = self.model.members[member](torch.from_numpy(features), member == 0)
        return MOVES[b if logit.item() > 0 else a]


def load_policy(weights_path):
    model = Portfolio()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(model)
