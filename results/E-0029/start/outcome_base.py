"""Выбор между двумя конкретными станциями одного вида по текущему BlindView."""
import numpy as np
import torch
from torch import nn
from joint_base import Encoder, Model, MOVES


PAIR_DIM = 2 * (36 + 58) + 4


class OutcomeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = Model()
        self.joint.requires_grad_(False)
        self.gate = nn.Sequential(nn.Linear(PAIR_DIM, 64), nn.ReLU(), nn.Linear(64, 32),
                                  nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -.05)
        self.register_buffer("threshold", torch.tensor(0.))


class Policy:
    def __init__(self, net):
        self.net = net
        self.encode = Encoder(net.joint.legacy)

    @torch.inference_mode()
    def proposal(self, view):
        z, (sites, t0, _, _) = self.encode(view)
        actions = z[3].argmax(axis=1)
        a0 = int(actions[t0])
        mask = (z[4] == z[4][t0]) & (z[2] > -999) & (actions != a0)
        if not mask.any():
            return (int(sites[t0]), a0), None, None
        point, _, near = self.net.joint(*(torch.from_numpy(a) for a in z))
        point = point.numpy()
        t1 = int(np.where(mask, point, -10000.).argmax())
        a1 = int(actions[t1])
        near = np.clip(near.numpy(), -20., 20.)
        pair = np.concatenate((z[0][t0], z[0][t1], z[1][t0, a0], z[1][t1, a1],
                               [point[t0], point[t1], near[t0], near[t1]])).astype(np.float32)
        return (int(sites[t0]), a0), (int(sites[t1]), a1), pair

    @torch.inference_mode()
    def __call__(self, view):
        original, alternative, pair = self.proposal(view)
        if pair is not None and self.net.gate(torch.from_numpy(pair)).item() > self.net.threshold.item():
            return MOVES[alternative[1]]
        return MOVES[original[1]]


def load_policy(weights_path):
    net = OutcomeNet()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())
