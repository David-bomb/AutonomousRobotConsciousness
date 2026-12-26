"""Физическая политика E-0053. Единственный вход контроллера — текущий BlindView."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E47 = ROOT / "results/E-0047"
sys.path.insert(0, str(E47))
from policy_impl import BlindView, MOVES, OFFSETS, CENTER, SIZE, NUM, Spatial, features, edges
from guard_base import GuardedPolicy, PhysicalNet

TEACHER = E47 / "runs/J02t/frozen.pt"
GUARD = ROOT / "results/E-0021/conditional/runs/dagger-frozen.pt"
TEACHER_HASH = "b8c86c43f2ea950ba340b82223caf4f96404be0217e136313a5e1d6e39fa9daa"
GUARD_HASH = "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tie_masks(local, legal):
    """Bit a records that command a begins a shortest path to this cell."""
    mask = np.zeros(NUM, dtype=np.uint8)
    ids = np.flatnonzero(legal)
    if not len(ids):
        return mask
    v = local.ravel()
    valid = (v != 2) & (v != 0)
    s, t, i, j = edges(SIZE, SIZE)
    use = valid[s] & valid[t] & valid[i] & valid[j]
    costs = np.where(v == 1, 1.5, 1.)
    graph = csr_matrix((costs[t[use]], (s[use], t[use])), shape=(NUM, NUM))
    sources = CENTER + OFFSETS[ids, 0] + SIZE * OFFSETS[ids, 1]
    lengths = dijkstra(graph, directed=True, indices=sources) + costs[sources, None]
    minimum = lengths.min(axis=0)
    tied = (lengths == minimum) & np.isfinite(minimum)
    tied[:, CENTER] = False
    return ((1 << ids) @ tied).astype(np.uint8)


def vote_table():
    masks = torch.arange(256)[:, None]
    chosen = (masks & (1 << torch.arange(8))) != 0
    return chosen.float() / chosen.sum(1, keepdim=True).clamp_min(1)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = Spatial()
        self.gate = nn.Linear(18, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(.55 / .45))
        self.register_buffer("votes", vote_table(), persistent=False)

    def forward(self, local, overview, scalar, legal, masks, guard):
        direct_logits, point_logits = self.spatial(local, overview, scalar, legal)
        direct = direct_logits.softmax(-1)
        point = point_logits.softmax(-1)
        parts = (point.unsqueeze(1) @ self.votes[masks.long()]).squeeze(1)
        mass = parts.sum(1, keepdim=True)
        vote = torch.where(mass > 0, parts / torch.where(mass > 0, mass, 1.), direct)
        share = self.gate(scalar.float()).sigmoid()
        physical = share * F.one_hot(guard.long(), 8) + (1 - share) * .5 * (direct + vote)
        return physical, point, share.squeeze(1)


def make_actor(arm="A", weights=None):
    net = Actor()
    if weights is None:
        if sha(TEACHER) != TEACHER_HASH:
            raise ValueError("Unexpected E47 checkpoint")
        net.spatial.load_state_dict(torch.load(TEACHER, map_location="cpu", weights_only=True))
    else:
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    if arm == "B":
        net.spatial.requires_grad_(False)
        net.spatial.point.requires_grad_(True)
        net.spatial.direct.requires_grad_(True)
    return net


def make_guard():
    if sha(GUARD) != GUARD_HASH:
        raise ValueError("Unexpected G05 checkpoint")
    net = PhysicalNet().eval().requires_grad_(False)
    net.load_state_dict(torch.load(GUARD, map_location="cpu", weights_only=True))
    return GuardedPolicy(net)


class Encoder:
    def __init__(self, guard):
        self.guard = guard
        self.encode = lru_cache(maxsize=256)(self._encode)

    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        local, overview, scalar, legal = features(view)
        g = MOVES.index(self.guard(view))
        if legal.any() and not legal[g]:
            raise ValueError("G05 selected an illegal move")
        return local, overview, scalar, legal, tie_masks(local, legal), np.int64(g)


def tensors(items, device):
    return [torch.as_tensor(np.stack(group), device=device) for group in zip(*items)]


class Policy:
    def __init__(self, actor, guard):
        self.actor = actor.eval()
        self.encoder = Encoder(guard)
        self.evaluate = lru_cache(maxsize=256)(self._evaluate)

    @torch.inference_mode()
    def _evaluate(self, view):
        data = self.encoder.encode(view)
        prob, _, share = self.actor(*tensors([data], "cpu"))
        return data, prob[0].numpy(), float(share[0])

    def __call__(self, view):
        return MOVES[self.evaluate(view)[1].argmax()]


def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(make_actor(weights=weights_path), make_guard())
