"""Одиночное решение о направлении к конкретной станции на старте."""
import numpy as np
import torch
from torch import nn
from guard_base import GuardedPolicy
from outcome_base import OutcomeNet, Policy as Proposal, PAIR_DIM, MOVES


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.outcome = OutcomeNet()
        self.outcome.requires_grad_(False)
        self.rank = nn.Linear(PAIR_DIM+1, 1)
        nn.init.zeros_(self.rank.weight)
        nn.init.constant_(self.rank.bias, -.05)
        self.register_buffer("center", torch.zeros(PAIR_DIM+1))
        self.register_buffer("scale", torch.ones(PAIR_DIM+1))
        self.register_buffer("threshold", torch.tensor(0.))

    def forward(self, x):
        with torch.no_grad():
            v = torch.cat([x, self.outcome.gate(x)], dim=-1)
        return self.rank(((v-self.center)/self.scale).clamp(-4, 4)).squeeze(-1)


class Policy:
    def __init__(self, net):
        self.net = net
        self.proposer = Proposal(net.outcome)
        self.continuation = GuardedPolicy(net.outcome.joint.legacy)

    @torch.inference_mode()
    def __call__(self, view):
        if view.last_move is not None:
            return self.continuation(view)
        original, alternative, pair = self.proposer.proposal(view)
        if pair is not None and self.net(torch.from_numpy(pair)).item() > self.net.threshold.item():
            return MOVES[alternative[1]]
        return MOVES[original[1]]


def load_policy(weights_path):
    net = Model()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())
