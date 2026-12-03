"""Memoryless selector between G05 and a path to an electrically weighted exit."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from exits import layout
from guard_base import GuardedPolicy, PhysicalNet
from policy import MOVES, BlindView


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.select = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.select[-1].weight)
        nn.init.zeros_(self.select[-1].bias)

    def forward(self, ctx, prior, actions):
        correction = 3*self.select(ctx).tanh()
        scores = prior + torch.cat((torch.zeros_like(correction), correction), -1)
        return torch.where(actions.unsqueeze(-1) == torch.arange(8,device=ctx.device),
                           scores.unsqueeze(-1), -10000.).amax(-2)


class Encoder:
    def __init__(self, net, mode="current"):
        self.net = net
        self.mode = mode
        self.guard = GuardedPolicy(net.guard)
        self.layout = lru_cache(maxsize=4)(layout)
        self.encode = lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x, base, _, target = self.guard.inputs(view)
        original = int(self.net.guard(torch.from_numpy(x), torch.from_numpy(base)).argmax())
        actions = np.array([original,original], np.int64)
        prior = np.array([0.,-10000.], np.float32)
        ctx = np.zeros(12,np.float32)
        if self.mode == "off":
            return ctx, prior, actions, "off"
        w = len(view.memory[0])
        px, py = view.position
        goal = (py+view.dy)*w+px+view.dx
        forest, reason = self.layout(view.memory,goal)
        if forest is None:
            return ctx, prior, actions, reason
        ty, tx = divmod(target,w)
        kind = "B" if target == goal else view.memory[ty][tx]
        reading = view.fuel_distance if kind=="F" else view.repair_distance if kind=="R" else None
        measured = None
        if reading is not None and max(abs(px-tx),abs(py-ty)) <= reading:
            alternatives = ((x,y) for y,row in enumerate(view.memory) for x,ch in enumerate(row)
                            if ch==kind and (x,y)!=(tx,ty))
            if all(max(abs(px-x),abs(py-y)) > reading for x,y in alternatives):
                measured = reading
        advice = forest.proposal(py*w+px,target,self.mode=="uniform",measured)
        if advice is None:
            return ctx, prior, actions, "no_exit"
        action, share, mass, prefix, internal = advice
        dx,dy = MOVES[action].value
        if view.window[1+dy][1+dx]=="#":
            return ctx, prior, actions, "physical_wall"
        prior[1] = 2. if internal else np.log(max(.00001,share)/.26)
        actions[1] = action
        ctx[:] = [kind=="B", kind=="F", kind=="R", share, mass, min(2.,prefix/15),
                  internal, measured is not None, action==original, min(2.,forest.evidence/60),
                  forest.frame, float(forest.hypothesized.mean())]
        return ctx, prior, actions, "fixed" if internal else "exit"


class Policy:
    def __init__(self, net, mode="current"):
        self.net = net
        self.encoder = Encoder(net,mode)

    @torch.no_grad()
    def __call__(self, view):
        return MOVES[int(self.net(*(torch.from_numpy(a) for a in self.encoder.encode(view)[:3])).argmax())]


def load_policy(weights_path):
    net = Network()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return Policy(net.eval())
