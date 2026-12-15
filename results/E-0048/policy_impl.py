"""Stateless certificates and eight-command actor for the E-0018 BlindView."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = HERE.parent / "E-0021/conditional/guarded"
sys.path[:0] = [str(ROOT), str(HERE.parent / "E-0018")]
from policy import BlindView, MOVES, edges


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, G / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


route = module("fl48_route", "route_base.py")
old = {k: sys.modules.get(k) for k in ("route_base", "direction_base")}
try:
    sys.modules["route_base"] = route
    sys.modules["direction_base"] = module("fl48_direction", "direction_base.py")
    guarded = module("fl48_guard", "policy_impl.py")
finally:
    for k, mod in old.items():
        if mod is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = mod


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=32)
def regions(memory, goal, on_goal):
    h, w = len(memory), len(memory[0])
    cells = np.frombuffer("".join(memory).encode("ascii"), np.uint8)
    known = cells != ord("?")
    road = known & (cells != ord("#"))
    complete = ndimage.minimum_filter(known.reshape(h,w), size=3, mode="constant", cval=True).ravel()
    legacy = complete & road
    center = legacy.copy()
    if not on_goal:
        center[goal] = False
    src, dst, p, q = edges(h, w)
    support = road[p] & road[q]
    demand = known & ~np.isin(cells, [ord("F"), ord("R")])

    def labels(mask):
        keep = mask[src] & mask[dst] & support
        graph = csr_matrix((np.ones(int(keep.sum()), np.uint8), (src[keep], dst[keep])),
                           shape=(h*w, h*w))
        return connected_components(graph, directed=False, return_labels=True)[1]

    def missing(mask):
        cover = ndimage.maximum_filter(mask.reshape(h,w), size=3, mode="constant", cval=False)
        return bool(np.any(demand & ~cover.ravel()))

    groups = []
    for glyph in "FR":
        sites = cells == ord(glyph)
        allow = center & ~sites
        groups.append((sites, allow, labels(allow), missing(allow), missing(legacy & ~sites)))
    return center, labels(center), groups, missing


@lru_cache(maxsize=192)
def certificate(view):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    x, y = view.position
    w = len(view.memory[0])
    pos = y*w+x
    goal = (y+view.dy)*w+x+view.dx
    center, full, groups, missing = regions(view.memory, goal, goal==pos)
    if not center[pos]:
        raise ValueError("Current clipped observation footprint incomplete")
    previous = pos
    if view.last_move is not None and view.moved:
        dx, dy = view.last_move.value
        previous = (y-dy)*w+x-dx
    result = []
    for sites, allow, labels, local, legacy in groups:
        direct = bool(sites[pos] or sites[previous])
        negative = not bool(np.any(sites & center & (full==full[pos])))
        graph = direct or local or (not negative and missing(allow & (labels==labels[pos])))
        result.append((direct or legacy, direct or local, graph, negative, direct))
    return tuple(result)


class Routes(route.RouteEncoder):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def _encode(self, view):
        x, y = view.position
        geom = list(self.geometry(view.memory, (y+view.dy)*len(view.memory[0])+x+view.dx))
        certs = certificate(view)
        k = 2 if self.mode=="global" else 1
        geom[4] = np.array([0.] + [1. if c[k] else 0. if c[3] else .35 for c in certs])
        proxy = SimpleNamespace(single=self.single, geometry=lambda memory, goal: geom)
        return route.RouteEncoder._encode(proxy, view)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(62,24), nn.Tanh(), nn.Linear(24,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, prior):
        return prior + self.layers(features).squeeze(-1)


@lru_cache(maxsize=1)
def foundation():
    path = G.parent / "runs/G05-u12.pt"
    if sha(path)!="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980":
        raise ValueError("G05 checkpoint differs")
    net = guarded.PhysicalNet()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.requires_grad_(False).eval()


class Actor:
    def __init__(self, net, mode):
        self.net = net
        self.mode = mode
        self.base = guarded.GuardedPolicy(foundation())
        self.base.route = Routes(mode)
        self.encode = lru_cache(maxsize=64)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        x, prior, _, _ = self.base.inputs(view)
        base = self.base.net(torch.from_numpy(x), torch.from_numpy(prior)).numpy()
        certs = certificate(view)
        k = 2 if self.mode=="global" else 1
        bits = [c[k] for c in certs]+[c[3] for c in certs]
        return np.column_stack((x, np.broadcast_to(bits, (8,4)))).astype(np.float32), base

    @torch.no_grad()
    def __call__(self, view):
        x, base = self.encode(view)
        return MOVES[self.net(torch.from_numpy(x), torch.from_numpy(base)).argmax().item()]


def load_policy(weights_path, mode="global"):
    torch.set_num_threads(1)
    net = Correction()
    net.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
    return Actor(net.eval(), mode)
