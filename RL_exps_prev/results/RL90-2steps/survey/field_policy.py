"""Estimate which parts of the local map can lie on shortest routes to each landmark type."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from composed import correction, early_score, late_scores
from directional import DX, DY
from goal_model import HERE, observed_input
from spatial_model import SIDE, SCALARS


def block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
                         nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class RouteFields(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 8)
        self.geometry = nn.Sequential(nn.Linear(SCALARS, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 16))
        self.local = block(33, 32)
        self.middle = block(32, 36, 2)
        self.coarse = block(36, 48, 2)
        self.global_map = nn.Sequential(nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(48 * 9, 32), nn.SiLU())
        self.up1 = block(48 + 36, 32)
        self.up2 = block(32 + 32, 28)
        self.field = nn.Conv2d(28, 6, 1)
        self.edge = nn.Sequential(nn.Linear(28 + 6 + 32 + 16, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 6))
        yy, xx = torch.meshgrid(torch.arange(SIDE) - SIDE//2, torch.arange(SIDE) - SIDE//2, indexing="ij")
        self.register_buffer("xx", xx.float())
        self.register_buffer("yy", yy.float())
        self.register_buffer("u", torch.tensor(DX))
        self.register_buffer("v", torch.tensor(DY))
        self.register_buffer("scales", torch.tensor([25]*10 + [30,30,2,2,1,1,1,1,25,25,30,30,60,60,1,25]))

    def forward(self, x):
        b = len(x)
        pixels = x[:, :SIDE*SIDE].reshape(b, SIDE, SIDE).long()
        z = x[:, SIDE*SIDE:].float() - 100
        geo = self.geometry(z / self.scales)
        xx, yy = self.xx[None], self.yy[None]
        extra = [xx.expand(b,-1,-1)/12, yy.expand(b,-1,-1)/12,
                 (xx + z[:,16,None,None]).remainder(2).expand(-1,SIDE,SIDE),
                 (yy + z[:,17,None,None]).remainder(2).expand(-1,SIDE,SIDE)]
        for j in range(5):
            delta_x = (xx - z[:,2*j,None,None]).abs()
            delta_y = (yy - z[:,2*j+1,None,None]).abs()
            extra.append(1 / (1 + (delta_x + delta_y) / 4))
        planes = torch.cat([self.embedding(pixels).permute(0,3,1,2), torch.stack(extra, 1),
                            geo[:,:,None,None].expand(-1,-1,SIDE,SIDE)], 1)
        local = self.local(planes)
        middle = self.middle(local)
        coarse = self.coarse(middle)
        up = self.up1(torch.cat([middle, F.interpolate(coarse, size=middle.shape[-2:], mode="nearest")], 1))
        up = self.up2(torch.cat([local, F.interpolate(up, size=local.shape[-2:], mode="nearest")], 1))
        maps = self.field(up)
        adjacent = torch.cat([up,maps],1)[:,:,SIDE//2+self.v,SIDE//2+self.u].transpose(1,2)
        context = torch.cat([self.global_map(coarse),geo],1)[:,None].expand(-1,8,-1)
        return maps, self.edge(torch.cat([adjacent,context],2))


@lru_cache(1)
def model():
    net = RouteFields()
    net.load_state_dict(torch.load(HERE / "route-fields.pt", weights_only=True, map_location="cpu"))
    return net.eval().requires_grad_(False)


@lru_cache(4096)
@torch.inference_mode()
def estimate(view, pair):
    x, perm = observed_input(view, pair)
    net = model()
    maps, edges = net(torch.from_numpy(x))
    route = maps[0,1:4,SIDE//2+net.v,SIDE//2+net.u].T.sigmoid().numpy()[perm]
    return route, edges[0].sigmoid().numpy()[perm]


def options():
    return [(0.,0.,0.,0)] + [(route, safe, optimal, slack) for slack in (3,12,99)
                             for route,safe,optimal in [(.45,.30,.15),(1.2,.45,.3),(.5,1.25,.7),(1.7,.9,.15)]]


def scores(view, pair, params):
    tail = late_scores(view, pair, 1)
    if tail is not None:
        return correction().adjust(view,pair,tail,True), True
    q = early_score(view,pair)
    legal = q > -1.e5
    route_gain, safe_gain, optimal_gain, limit = params
    d = np.array([view.fuel_distance, view.repair_distance])
    stock = np.array([view.fuel, 2*view.health-1])
    slack = stock-d
    if route_gain and legal.sum()>1 and slack.min()<=limit:
        route, outcomes = estimate(view,pair)
        priority = -slack/5 + .8*np.clip((stock[::-1]-2*d-d[::-1])/8,-3,3)
        priority[d == 0] = -100
        preference = np.exp((priority-priority.max()).clip(-30,0))
        preference /= preference.sum()
        survival = outcomes[:,:3] @ np.array([.4,.35,.25])
        optimal = outcomes[:,3:] @ np.array([.6,.25,.15])
        q = np.where(legal, q + route_gain*(route[:,:2]@preference) + safe_gain*survival + optimal_gain*optimal, -1.e6)
    return correction().adjust(view,pair,q,False), False
