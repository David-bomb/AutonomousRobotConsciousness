"""Memoryless estimates of two frozen options on the current E-0018 observation."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
GUARD = R / "E-0021/conditional/guarded"
sys.path[:0] = [str(ROOT), str(R / "E-0018")]
from policy import MOVES, BlindView


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


old_modules = {name: sys.modules.get(name) for name in ("route_base", "direction_base")}
try:
    for name in old_modules:
        sys.modules[name] = module(name, GUARD / (name + ".py"))
    g = module("po_guard", GUARD / "policy_impl.py")
finally:
    for name, old in old_modules.items():
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old
c = module("po_completion", R / "E-0020/completion/policy_impl.py")
WEIGHTS = {
    "G": (GUARD.parent / "runs/G05-u12.pt", "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
    "C": (R / "E-0020/completion/runs/before.pt", "9e03993887f03048fcb7e6267e7be2e5ddd8cc8e96c477003da4abfeb67be41b"),
}
DIM = 2*c.VARS + g.PhysicalNet().turn[0].in_features + 2
THRESHOLD = .025


def frozen():
    models = []
    for key, cls in (("G", g.PhysicalNet), ("C", c.PhysicalNet)):
        path, expected = WEIGHTS[key]
        if sha(path) != expected:
            raise ValueError(f"{key} weight digest changed")
        model = cls()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models.append(model.requires_grad_(False).eval())
    return tuple(models)


class Estimator(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(DIM, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


def initial():
    heads = nn.ModuleList()
    for seed in (3111, 3112, 3113):
        torch.manual_seed(seed)
        heads.append(Estimator())
    return heads


class Actor:
    def __init__(self, models, heads, single=False, memo=False):
        self.g = g.GuardedPolicy(models[0])
        self.c = models[1]
        self.heads = heads
        self.single = single
        if memo:
            # Training branches share only pure functions of the full immutable view.
            self.guard = lru_cache(maxsize=384)(self.guard)
            self.completion = lru_cache(maxsize=384)(self.completion)

    @torch.inference_mode()
    def guard(self, view):
        xx, base, _, _ = self.g.inputs(view)
        logits = self.g.net(torch.from_numpy(xx), torch.from_numpy(base)).numpy()
        return int(logits.argmax()), xx, logits

    @torch.inference_mode()
    def completion(self, view):
        xx, prior = c.encode(view)
        logits = self.c(torch.from_numpy(xx), torch.from_numpy(prior)).numpy()
        return int(logits.argmax()), xx, logits

    def options(self, view):
        if type(view) is not BlindView:
            raise TypeError("Expected BlindView")
        a, xx, gs = self.guard(view)
        b, yy, cs = self.completion(view)
        x = np.concatenate((yy[a], yy[b], xx[b]-xx[a], [gs[b]-gs[a], cs[b]-cs[a]]))
        return a, b, np.clip(x, -5., 5.).astype(np.float32)

    @torch.inference_mode()
    def choose(self, view):
        a, b, x = self.options(view)
        if a == b:
            return a, a, b, False
        tensor = torch.from_numpy(x)
        if self.single:
            value = self.heads[0](tensor)
        else:
            value = torch.stack([head(tensor) for head in self.heads]).mean()
        use = value.item() > THRESHOLD
        return (b if use else a), a, b, use

    def __call__(self, view):
        return MOVES[self.choose(view)[0]]


def load_policy(weights_path):
    torch.set_num_threads(1)
    heads = initial().eval()
    heads.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
    return Actor(frozen(), heads)
