"""BlindView -> learned road probabilities -> route scores -> physical Move."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DIPLOM = HERE.parents[2]
sys.path[:0] = [str(DIPLOM / "results/E-0018"), str(DIPLOM)]
from policy import MOVES, edges

_spec = importlib.util.spec_from_file_location("e0020_itinerary_source", HERE.parent / "itinerary/policy_impl.py")
itinerary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(itinerary)


def channels(cells, goal):
    height, width = cells.shape
    goal_plane = np.zeros(height * width, np.float32)
    goal_plane[goal] = 1.
    wall = cells == ord("#")
    unknown = cells == ord("?")
    return np.stack((~(wall | unknown), wall, unknown, cells == ord("F"),
                     cells == ord("R"), goal_plane.reshape(height, width))).astype(np.float32)


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU())


class RoadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(6, 12)
        self.second = block(12, 24)
        self.middle = block(24, 48)
        self.up2 = block(48 + 24, 24)
        self.up1 = block(24 + 12, 12)
        self.out = nn.Conv2d(12, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        height, width = x.shape[-2:]
        x = F.pad(x, (0, -width % 4, 0, -height % 4))
        a = self.first(x)
        b = self.second(F.max_pool2d(a, 2))
        c = self.middle(F.max_pool2d(b, 2))
        c = self.up2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="nearest"), b), dim=1))
        c = self.up1(torch.cat((F.interpolate(c, size=a.shape[-2:], mode="nearest"), a), dim=1))
        return self.out(c)[:, 0, :height, :width]


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.roads = RoadNet()
        self.head = itinerary.Network()


class Policy:
    def __init__(self, net):
        self.net = net
        self.device = next(net.parameters()).device
        self.encoder = itinerary.RouteEncoder()
        self.encoder.geometry = lru_cache(maxsize=3)(self.geometry)

    @torch.inference_mode()
    def geometry(self, memory, goal):
        base = itinerary.geometry(memory, goal)
        h, w = len(memory), len(memory[0])
        cells = np.frombuffer("".join(memory).encode("ascii"), np.uint8)
        x = channels(cells.reshape(h, w), goal)
        prob = self.net.roads(torch.from_numpy(x)[None].to(self.device)).sigmoid()[0].cpu().numpy().ravel()
        unknown = cells == ord("?")
        if np.all(prob[unknown] == 0.5):
            return base
        wall = cells == ord("#")
        start, end, side1, side2 = edges(h, w)
        allowed = ~(wall[start] | wall[end] | wall[side1] | wall[side2])
        speculative = unknown[start] | unknown[end] | unknown[side1] | unknown[side2]
        diag = (start != side1) & (start != side2)
        wall_fraction = wall.sum() / max(1, (~unknown).sum())
        risk = 0.32 + wall_fraction * (0.85 + 1.4 * diag)
        confidence = np.where(unknown, prob, 1.)
        if unknown[goal]:
            confidence[goal] = .5
        p_min = np.minimum(np.minimum(confidence[start], confidence[end]),
                           np.minimum(confidence[side1], confidence[side2]))
        weights = 1. + speculative * risk * np.exp(2. * (.5 - p_min))
        graph = csr_matrix((weights[allowed], (start[allowed], end[allowed])),
                           shape=(h*w, h*w))
        dist = np.minimum(dijkstra(graph, indices=base[2]), 1e4)
        return (dist, *base[1:])

    @torch.inference_mode()
    def logits(self, view):
        features, prior = self.encoder.encode(view)
        return self.net.head(torch.from_numpy(features).to(self.device),
                             torch.from_numpy(prior).to(self.device))

    def __call__(self, view):
        return MOVES[int(self.logits(view).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    net = Navigator()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())

