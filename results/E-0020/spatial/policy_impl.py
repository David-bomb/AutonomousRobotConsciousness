"""Stateless move scoring on the public E-0018 observation."""
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from maze.interface import Move

MOVES = tuple(Move)
DELTA = tuple(move.value for move in MOVES)
assert DELTA == ((0,-1), (1,0), (0,1), (-1,0), (1,-1), (1,1), (-1,1), (-1,-1))
NATIVE = ctypes.CDLL(str(HERE / "spatial.dll"))
FIELDS = NATIVE.spatial_fields
FIELDS.restype = None
FIELDS.argtypes = [ctypes.c_char_p] + [ctypes.c_int]*11 + [
    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
]


def features(view, proof=True):
    memory = view.memory
    h, w = len(memory), len(memory[0])
    x, y = view.position
    target = np.zeros((3, 10), dtype=np.float32)
    action = np.zeros((8, 3, 5), dtype=np.float32)
    mask = np.zeros(8, dtype=np.uint8)
    # The canonical memory already incorporates the current window.
    FIELDS("".join(memory).encode("ascii"), w, h, x, y, x+view.dx, y+view.dy,
           -1 if view.fuel_distance is None else view.fuel_distance,
           -1 if view.repair_distance is None else view.repair_distance,
           -1 if view.last_move is None else DELTA.index(view.last_move.value),
           int(view.moved is True), int(proof), target, action, mask)
    if not mask.any():
        mask[0] = 1
    return target, action, mask.astype(bool)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.target_net = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 1))
        self.move_net = nn.Sequential(nn.Linear(15, 16), nn.Tanh(), nn.Linear(16, 1))
        for head in (self.target_net, self.move_net):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, t, a, mask):
        # Smooth arbitration changes the eight logits directly at every observation.
        service = t[..., 1] + t[..., 2]
        base = service*(t[..., 4] - 0.95 - 0.9*t[..., 9] - 10*t[..., 7] - 2.8*t[..., 8])
        preference = base + self.target_net(t).squeeze(-1)
        mix = (preference*4).masked_fill(t[...,3] == 0, -1e6).softmax(-1)
        prior = -2.7*a[...,0] - 3.2*a[...,1] - 0.45*a[...,2] + 0.15*a[...,3] + 0.15*a[...,4]
        context = t.unsqueeze(-3).expand(*a.shape[:-1], 10)
        corrections = self.move_net(torch.cat((context,a), -1)).squeeze(-1)
        logits = ((prior + corrections)*mix.unsqueeze(-2)).sum(-1)
        return logits.masked_fill(~mask, -1e6)


class Frozen:
    __slots__ = ("net", "proof")

    def __init__(self, net, proof=True):
        self.net = net.eval()
        self.proof = proof

    @torch.inference_mode()
    def choose_features(self, xs):
        logits = self.net(*(torch.from_numpy(x) for x in xs))
        return MOVES[int(logits.argmax())]

    def __call__(self, view):
        return self.choose_features(features(view, self.proof))


def load_policy(weights_path):
    """CPU, float32, first maximum in canonical Move order; one object per episode."""
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    net = Actor()
    net.load_state_dict(state)
    return Frozen(net)
