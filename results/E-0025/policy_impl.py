"""Neural physical logits and conditional lattice samples from the current BlindView."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from policy import MOVES, BlindView
from route_base import RouteEncoder, Network as Itinerary


library = ctypes.CDLL(str(Path(__file__).with_name("lattice.dll")))
infer = library.infer_lattice
float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
infer.argtypes = [ctypes.c_char_p] + [ctypes.c_int] * 11 + [float_array, float_array]
infer.restype = None


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = Itinerary().requires_grad_(False)
        self.mix = nn.Sequential(nn.Linear(9, 20), nn.Tanh(), nn.Linear(20, 4))
        nn.init.zeros_(self.mix[-1].weight)
        with torch.no_grad():
            self.mix[-1].bias.copy_(torch.tensor([1.3, .4, -1.5, 1.8]))

    def forward(self, meta, votes, base):
        weights = self.mix(meta)
        direction = (votes * weights[..., :3].softmax(-1).unsqueeze(-2)).sum(-1)
        strength = torch.nn.functional.softplus(weights[..., 3])
        confidence = meta[..., 0] * meta[..., 2] * (.45 + .55 * meta[..., 3])
        delta = (strength * confidence).unsqueeze(-1) * (2 * direction - 1)
        return base + delta


class Encoder:
    def __init__(self, net, mode="fit"):
        self.net = net
        self.mode = mode
        self.route = RouteEncoder()
        self.encode = lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        feat, prior, selected = self.route.encode(view)
        device = next(self.net.base.parameters()).device
        scores = (torch.as_tensor(prior, device=device) +
                  self.net.base.adjust(torch.as_tensor(feat, device=device)).squeeze(-1)).cpu().numpy()
        a, k = np.unravel_index(scores.argmax(), scores.shape)
        base = scores.max(axis=1)
        meta = np.zeros(9, np.float32)
        votes = np.zeros((8, 3), np.float32)
        if self.mode == "off" or (base > -1000).sum() < 2:
            return meta, votes, base
        x, y = view.position
        w, h = len(view.memory[0]), len(view.memory)
        bx, by = x + view.dx, y + view.dy
        sites = self.route.geometry(view.memory, by*w+bx)[2]
        target = sites[selected[a, k]]
        f = -1 if view.fuel_distance is None else view.fuel_distance
        r = -1 if view.repair_distance is None else view.repair_distance
        raw = np.zeros(7, np.float32)
        infer("".join(view.memory).encode("ascii"), w, h, x, y, bx, by,
              int(target % w), int(target // w), f, r, int(self.mode == "fit"), raw, votes)
        if raw[6] > 0:
            meta[:] = (min(1., raw[0]/18), min(1., raw[1]/4), 1/(1+.18*raw[2]),
                       min(1., raw[4]/5), raw[5], raw[6]/16, k==0, k==1, k==2)
        return meta, votes, base


class Policy:
    def __init__(self, net, mode="fit"):
        self.net = net
        self.encoder = Encoder(net, mode)

    @torch.no_grad()
    def __call__(self, view):
        data = self.encoder.encode(view)
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in data)).argmax())]


def load_policy(weights_path):
    net = Network()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())

