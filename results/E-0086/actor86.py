"""Public actor for E86. No simulator object, step counter, resource or previous model state."""

from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(r"C:\Users\David\University\Diplom")
sys.path.extend([str(ROOT), str(ROOT/"results/E-0018"), str(ROOT/"results/E-0078")])
from policy import BlindView, MOVES
from route_base import RouteEncoder
from cert86 import verify_pair
from world86 import Graph, Scene, public, search


FEATURE_COUNT = 25


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURE_COUNT, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, prior):
        return prior + self.layers(features).squeeze(-1)


def membership(mask):
    return np.array([bool(mask & (1 << i)) for i in range(8)], dtype=np.float32)


class Actor:
    def __init__(self, mode, budget):
        if mode not in ("both", "none") or budget not in (2, 4, 8):
            raise ValueError("unregistered physical configuration")
        self.mode = mode
        self.budget = budget
        self.routes = RouteEncoder()
        self.inputs = lru_cache(maxsize=96)(self._inputs)

    def clear(self):
        self.inputs.cache_clear()
        self.routes.encode.cache_clear()
        self.routes.geometry.cache_clear()

    def _inputs(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        # Strip both observed readings at the information boundary of the control arm.
        effective = replace(view, fuel_distance=None, repair_distance=None) if self.mode == "none" else view
        scene = Scene(public(effective))
        optimistic = Graph(scene, scene.high).sensors()
        prior_view = replace(effective, fuel_distance=optimistic[0], repair_distance=optimistic[1])
        route_features, proposal, sites_for = self.routes.encode(prior_view)
        action, kind = np.unravel_index(proposal.argmax(), proposal.shape)
        board_data = self.routes.geometry(view.memory, scene.goal_xy[1]*scene.w+scene.goal_xy[0])
        site = int(board_data[2][sites_for[action, kind]])
        address = (site % scene.w, site // scene.w)
        raw = proposal.max(axis=1)
        legal = raw > -9999
        prior = np.where(legal, np.maximum(-6, .75*(raw - raw.max())), -1e4).astype(np.float32)
        features = np.zeros((8, FEATURE_COUNT), np.float32)
        features[:, :8] = np.eye(8)
        features[:, 8] = np.clip(prior, -6, 0)/6
        features[:, 9] = legal
        features[:, 10+kind] = 1
        features[:, 13] = route_features[np.arange(8), kind, 12]  # possible reversal
        features[:, 14] = route_features[np.arange(8), kind, 13]  # local newly visible area
        fallback = True
        if scene.w*scene.h <= 4096 and legal.sum() > 1 and address != tuple(view.position):
            result = search(scene, address, self.budget, (self.mode,))
            evidence = result["modes"][self.mode]
            verify_pair(scene.obs, address, self.mode, evidence)
            if evidence["distinct_sets"]:
                fallback = False
                features[:, 15] = membership(result["universal_yes"])
                features[:, 16] = membership(result["universal_no"])
                features[:, 17] = membership(evidence["yes_mask"])
                features[:, 18] = membership(evidence["no_mask"])
                features[:, 19] = (features[:, 15] + features[:, 16] == 0)
                features[:, 20] = evidence["kind"] == "weak"
                features[:, 21] = evidence["kind"] == "strong"
                features[:, 22] = evidence["accepted"] / max(1, result["boards"])
                features[:, 23] = evidence["pruned"] / max(1, result["nodes"])
                features[:, 24] = math.log1p(max(abs(address[0]-view.position[0]), abs(address[1]-view.position[1])))/5
                prior += .08*features[:, 17] - .035*features[:, 18] + .10*(features[:, 15]-features[:, 16])
        if fallback:
            prior[:] = -1e4
            prior[action] = 0.
        return features, prior


class FrozenPolicy:
    def __init__(self, file):
        state = torch.load(file, map_location="cpu", weights_only=True)
        self.model = Head().eval()
        self.model.load_state_dict(state["head"])
        self.actor = Actor(state["mode"], state["budget"])

    @torch.no_grad()
    def __call__(self, view):
        x, p = self.actor.inputs(view)
        return MOVES[int(self.model(torch.from_numpy(x), torch.from_numpy(p)).argmax())]


def load_policy(weights_path):
    return FrozenPolicy(weights_path)
