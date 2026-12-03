"""The frozen route policy and a common rank-independent physical residual."""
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
spec = importlib.util.spec_from_file_location("e70_baseline", HERE.parent/"E-0039/policy_impl.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sys.path.insert(0,str(HERE))
from rank import locate
from policy import BlindView, MOVES, OFFSETS


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(14,32), nn.Tanh(), nn.Linear(32,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, prior, allowed):
        bias = 4*self.layers(features).squeeze(-1).tanh()
        return (prior+bias).masked_fill(~allowed,-1e4)


def load_head(path):
    head = Head()
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval()


class Policy:
    def __init__(self, head, mode="D", baseline=None):
        self.head = head.cpu().eval()
        self.mode = mode
        self.baseline = base.initial() if baseline is None else baseline
        self.encoder = base.Encoder()
        self.encode = lru_cache(maxsize=48)(self._encode)

    @torch.inference_mode()
    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("Expected standard BlindView")
        enc = self.encoder.encode(view)
        logits,_ = self.baseline(*base.single(enc))
        prior = logits[0].numpy()
        fld,pos,h = locate(view)
        allowed,legal,direct,current,after,fallback = fld.options(pos,h,self.mode)
        expected = legal if legal.any() else np.arange(8)==0
        if not np.array_equal(expected,enc[-2]):
            raise ValueError("Physical legality differs between encoders")
        dest = np.maximum(0,fld.dest[pos])
        dx,dy = OFFSETS.T
        prev = (0,0) if h is None else MOVES[h].value
        width = fld.width
        cells = [view.memory[i//width][i%width] for i in dest]
        here = view.window[1][1]
        scale = max(1,abs(view.dx),abs(view.dy))
        features = np.stack(np.broadcast_arrays(
            np.clip(prior-np.max(prior),-10,0)/5, dx*view.dx/scale, dy*view.dy/scale,
            (dx== -prev[0]) & (dy== -prev[1]), (dx==prev[0]) & (dy==prev[1]),
            *[np.log1p(max(0,v or 0))/5 for v in (view.fuel_distance,view.repair_distance)],
            *[v is not None for v in (view.fuel_distance,view.repair_distance)],
            here=="F", here=="R", np.equal(cells,"F"), np.equal(cells,"R"), fld.reveal[dest]
        ),axis=-1).astype(np.float32)
        if not legal.any():
            allowed = np.arange(8)==0
        return features,prior,allowed,(legal,direct,current,after,fallback)

    @torch.inference_mode()
    def __call__(self, view):
        x,p,m,_ = self.encode(view)
        return MOVES[int(self.head(*map(torch.from_numpy,(x,p,m))).argmax())]


def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_head(weights_path))

