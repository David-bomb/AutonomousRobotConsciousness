"""Early action preferences learned from real terminal rewards and demonstrations in training."""
from functools import lru_cache
import os
import numpy as np
import torch
from torch import nn
from directional import DirectionNet
from goal_model import HERE, observed_input
from rescue_model import reference


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = DirectionNet()
        self.actor = nn.Sequential(nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1))
        self.value = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, x):
        tokens = self.body.action[:-1](self.body.tokens(x))
        summary = tokens.amax(1, keepdim=True)
        q = self.actor(torch.cat((tokens, summary.expand_as(tokens)),2)).squeeze(2)
        v = self.value(torch.cat((summary[:,0],tokens.mean(1)),1)).squeeze(1)
        return q, v


@lru_cache(1)
def trained():
    network = ActorCritic()
    network.load_state_dict(torch.load(HERE/os.environ.get("RL90_VECTOR","vector-actor.pt"),map_location="cpu",weights_only=True))
    return network.eval().requires_grad_(False)


@lru_cache(4096)
@torch.inference_mode()
def predicted(view, pair):
    image, perm = observed_input(view, pair)
    q, v = trained()(torch.from_numpy(image))
    return q[0].numpy()[perm], float(v[0])


def options():
    return [(s, cutoff) for s,cutoff in [(0,100),(.08,100),(.18,100),(.38,100),(.7,100),
                                        (.18,4),(.38,4),(.7,4),(.38,12),(.7,12)]]


def scores(view, pair, parameters):
    q, legal, *_ = reference(view,pair)
    strength, cutoff = parameters
    if not strength or legal.sum()<=1 or min(view.fuel-view.fuel_distance,2*view.health-1-view.repair_distance)>cutoff:
        return q
    actor, _ = predicted(view, pair)
    return np.where(legal, q+strength*(actor-actor[legal].max()), -1.e6)
