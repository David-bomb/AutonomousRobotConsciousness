"""Native-resolution first-action fields. Inputs at inference are exclusively BlindView."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"results/E-0078"), str(ROOT/"results/E-0018"), str(ROOT)]
from policy import MOVES, OFFSETS, BlindView, edges
from service_expert import Ranker, site_features

RANK = ROOT/"results/E-0041/runs/Y05/frozen.pt"
RANK_SHA = "a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"
SYMBOLS = "?#.FRB"
CHANNELS = 20


def opening_fields(board, pos, goal, legal, speculative):
    """Directed distances from each legal neighbor. B is a sink, including when first."""
    h, w = board.shape
    cells = board.ravel()
    s, t, u, v = edges(h, w)
    blocked = cells == ord("#")
    allow = ~(blocked[s] | blocked[t] | blocked[u] | blocked[v]) & (s != goal)
    cost = np.ones(s.size)
    if speculative:
        unseen = cells == ord("?")
        cost += .5*(unseen[s] | unseen[t] | unseen[u] | unseen[v])
    g = csr_matrix((cost[allow], (s[allow], t[allow])), shape=(h*w, h*w))
    ids = np.flatnonzero(legal)
    answer = np.zeros((8, h*w), bool)
    if len(ids):
        near = pos + OFFSETS[ids, 0] + w*OFFSETS[ids, 1]
        lengths = dijkstra(g, directed=True, indices=near) + 1
        best = lengths.min(0)
        answer[ids] = (lengths == best) & np.isfinite(best)
        answer[:, pos] = False
    return answer.reshape(8, h, w)


def legal_moves(view):
    return np.array([all(view.window[j][i] != "#" for j, i in
                         ((1+dy,1+dx),(1,1+dx),(1+dy,1))) for dx,dy in OFFSETS])


def encode(view):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    h, w = len(view.memory), len(view.memory[0])
    x, y = view.position
    goal = (y+view.dy)*w + x+view.dx
    board = np.frombuffer("".join(view.memory).encode("ascii"), np.uint8).reshape(h,w)
    legal = legal_moves(view)
    prior = opening_fields(board, y*w+x, goal, legal, speculative=True)
    inputs = np.zeros((CHANNELS,h,w),np.float32)
    for i,c in enumerate(SYMBOLS):
        inputs[i] = board == ord(c)
    inputs[6,y,x] = 1
    inputs[7].flat[goal] = 1
    yy,xx=np.ogrid[:h,:w]
    inputs[8] = (xx-x)/max(1,w-1)
    inputs[9] = (yy-y)/max(1,h-1)
    for i,reading in enumerate((view.fuel_distance,view.repair_distance),10):
        inputs[i,y,x] = -1 if reading is None else np.log1p(reading)/4
    inputs[12:] = prior
    return inputs, legal


@lru_cache(maxsize=1)
def ranker():
    if hashlib.sha256(RANK.read_bytes()).hexdigest() != RANK_SHA:
        raise ValueError("address checkpoint SHA")
    weights = torch.load(RANK,map_location="cpu",weights_only=True)
    net = Ranker()
    net.load_state_dict({k.removeprefix("ranker."):v for k,v in weights.items() if k.startswith("ranker.")})
    return net.requires_grad_(False).eval()


@torch.no_grad()
def address_weights(view):
    x,kinds,valid,sites,*_ = site_features(view)
    score = ranker()(*(torch.from_numpy(a) for a in (x,kinds,valid)))
    weights = np.zeros((len(view.memory),len(view.memory[0])),np.float32)
    weights.ravel()[sites[valid]] = score[valid].softmax(0).numpy()
    return weights


class FieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(CHANNELS,24,3,padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(24,24,3,padding=d,dilation=d) for d in (1,2,4,8))
        self.output = nn.Conv2d(24,8,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,valid,legal):
        mask = valid[:,None]
        h = F.silu(self.stem(x)) * mask
        for layer in self.blocks:
            h = (h + F.silu(layer(h))) * mask
        logits = self.output(h) + 2*x[:,12:]
        return logits.masked_fill(~legal[:,:,None,None],-10000.)

    def physical(self,x,valid,legal,weights):
        fields = self(x,valid,legal).softmax(1)
        mass = (fields * weights[:,None]).sum((2,3))
        fallback = torch.zeros_like(mass)
        fallback[:,0] = 1
        return torch.where(legal.any(1,keepdim=True),mass,fallback)


def pad(items,device):
    h = max(x.shape[-2] for x in items)
    w = max(x.shape[-1] for x in items)
    result = np.zeros((len(items),*items[0].shape[:-2],h,w),items[0].dtype)
    for i,x in enumerate(items):
        result[i,...,:x.shape[-2],:x.shape[-1]] = x
    return torch.as_tensor(result,device=device)


def physical_batch(net,items,device):
    x,legal,weights = zip(*items)
    return net.physical(pad(x,device),pad([np.ones(a.shape[1:],bool) for a in x],device),
                        torch.as_tensor(np.stack(legal),device=device),pad(weights,device))


class Policy:
    def __init__(self,net):
        self.net = net.cpu().eval()
        self.inputs = lru_cache(maxsize=8)(self._inputs)

    @staticmethod
    def _inputs(view):
        x,legal=encode(view)
        return x,legal,address_weights(view)

    @torch.no_grad()
    def __call__(self,view):
        prob = physical_batch(self.net,[self.inputs(view)],"cpu")[0]
        return MOVES[int(prob.argmax())]


def load_policy(weights_path):
    net=FieldNet()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net)
