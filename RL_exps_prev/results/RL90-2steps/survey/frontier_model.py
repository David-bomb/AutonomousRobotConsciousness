"""Predict train-only physical viability and actual branch returns from a public observation."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from composed import correction, early_score, late_scores
from directional import DirectionNet
from goal_model import HERE, observed_input


class Frontier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DirectionNet()
        self.predict = nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,4))

    def forward(self, x):
        tokens = self.encoder.action[:-1](self.encoder.tokens(x))
        common = tokens.amax(1, keepdim=True).expand_as(tokens)
        return self.predict(torch.cat([tokens,common],2))


@lru_cache(1)
def trained():
    net = Frontier()
    net.load_state_dict(torch.load(HERE/"loss-frontier.pt",map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)


@lru_cache(2048)
@torch.inference_mode()
def estimates(v, pair):
    x, perm = observed_input(v,pair)
    return trained()(torch.from_numpy(x))[0].numpy()[perm]


def options():
    return [(0.,0.,0.)]+[(s,r,h) for s in (.35,1.0,3.0) for r,h in
                           ((0.,0.),(.5,0.),(.8,.40),(1.,.65))]


def scores(v,pair,config):
    late = late_scores(v,pair,1)
    if late is not None:
        return correction().adjust(v,pair,late,True),True
    q = correction().adjust(v,pair,early_score(v,pair),False)
    mask = q > -1.e5
    scale, returns, threshold = config
    if not scale or mask.sum()<2:
        return q,False
    values = estimates(v,pair)
    selected = int(q.argmax())
    # The eight-step hazard is supervised only for the action actually taken by wave4.
    # Use it solely to detect risk on that particular action.
    if 1./(1.+np.exp(-np.clip(values[selected,2],-20.,20.))) >= threshold:
        evidence = (1.-returns)*values[:,0] + returns*values[:,3]
        diff = np.clip(evidence - evidence[selected],-7.,7.)
        q = np.where(mask,q+scale*diff,-1.e6)
    return q,False
