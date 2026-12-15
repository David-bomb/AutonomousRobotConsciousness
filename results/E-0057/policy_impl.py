"""Stateless E57 actor and the two matched analytic initial policies."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE),str(ROOT/"results/E-0018"),str(ROOT)]
from guard_base import PhysicalNet, GuardedPolicy
from grammar import first_costs, fit, select
from policy import MOVES, BlindView


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.guard = PhysicalNet().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(6,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, prior, mask):
        return (prior + 3*self.head(features).squeeze(-1).tanh()).masked_fill(~mask,-torch.inf)


class Policy:
    def __init__(self, model, mode="structured"):
        self.model = model
        self.mode = mode
        self.guard = GuardedPolicy(model.guard)
        self.encode = lru_cache(maxsize=256)(self._encode)

    @torch.no_grad()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        base = MOVES.index(self.guard(view))
        mask = np.zeros(8,bool)
        mask[base] = True
        prior = np.zeros(8,np.float32)
        prior[base] = 1.
        x,y = view.position
        goal = x+view.dx,y+view.dy
        features = np.zeros((8,6),np.float32)
        motif = None
        if self.mode == "off":
            cause = "off"
        elif max(abs(view.dx),abs(view.dy)) <= 1:
            cause = "goal_window"
        elif not (matches := fit(view.memory,goal)):
            cause = "no_unique_motif"
        else:
            motif = select(matches,view.position)
            table,legal = first_costs(view,goal,motif,self.mode=="independent")
            mean = table.mean(0)
            # Compare only legal commands. A frozen baseline may try a wall on a trapped cell.
            if not legal.any():
                return features,prior,mask,base,motif,"no_legal"
            best = mean[legal].min()
            minima = legal & (np.abs(mean-best) <= 1e-6)
            chosen = int(np.flatnonzero(minima)[0])
            if minima.sum() > 1:
                cause = "tie"
            elif mean[base] - best < 1:
                cause = "small_gap"
            else:
                prior[base] = 0.
                prior[chosen] = 1.
                cause = "replace"
            if minima.sum() == 1:
                mask |= legal & (mean <= best+2)
            valid_table = np.where(legal,table,np.inf)
            votes = np.isclose(valid_table,valid_table.min(1,keepdims=True),rtol=0,atol=1e-6)
            features[:,0] = np.clip(mean[base]-mean,-8,8)/8
            features[:,1] = (votes / votes.sum(1,keepdims=True)).mean(0)
            features[:,2] = np.minimum(table.std(0),16)/16
            features[base,3] = 1.
            features[:,4] = motif.kind == "terraces"
            if view.moved and view.last_move is not None:
                dx,dy = view.last_move.value
                features[:,5] = [m.value == (-dx,-dy) for m in MOVES]
        return features,prior,mask,base,motif,cause

    @torch.no_grad()
    def __call__(self, view):
        features,prior,mask,*_ = self.encode(view)
        if mask.sum()==1:
            return MOVES[int(mask.argmax())]
        device = next(self.model.head.parameters()).device
        args = [torch.as_tensor(z,device=device) for z in (features,prior,mask)]
        return MOVES[int(self.model(*args).argmax().item())]


def load_policy(weights_path):
    model = Model()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model.eval())
