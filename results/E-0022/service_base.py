"""Оценка восьми физических ходов по одному текущему BlindView."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra
from torch import nn

from policy import BlindView, MOVES, OFFSETS, edges


def expand(mask, outside=False):
    """Множество клеток, видимых из выделенных позиций."""
    h, w = mask.shape
    padded = np.pad(mask, 1, constant_values=outside)
    return np.logical_or.reduce([padded[j:j+h, i:i+w] for j in range(3) for i in range(3)])


def service_evidence(cells, pos, src, dst, possible, symbol, n):
    """Допустимые центры исторических окон обязаны иметь открытые 3×3."""
    service = cells.ravel() == ord(symbol)
    if not service.any():
        return 0., 0.
    if service[pos]:
        return 1., 1.
    accessible = possible.ravel() & ~service
    keep = accessible[src] & accessible[dst]
    a, b = src[keep], dst[keep]
    graph = csr_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(n, n))
    reached = breadth_first_order(graph, pos, directed=True, return_predecessors=False)
    supported = np.zeros(n, bool)
    supported[reached] = True
    observed = (cells != ord("?")) & (cells != ord("F")) & (cells != ord("R"))
    forced = np.any(observed & ~expand(supported.reshape(cells.shape)))
    return float(forced), float(np.sum(possible.ravel() & service)) / max(1, service.sum())


VARS = 55


def encode(view, ablate=False):
    if type(view) is not BlindView:
        raise TypeError("Ожидался BlindView")
    h, w = len(view.memory), len(view.memory[0])
    n = h * w
    c = np.frombuffer("".join(view.memory).encode("ascii"), dtype=np.uint8)
    wall, unknown = c == ord("#"), c == ord("?")
    x, y = view.position
    pos = y*w + x
    goal = (y + view.dy)*w + x + view.dx
    src, dst, s1, s2 = edges(h, w)
    legal = ~(wall[src] | wall[dst] | wall[s1] | wall[s2])
    src, dst, s1, s2 = (v[legal] for v in (src, dst, s1, s2))
    spec = unknown[src] | unknown[dst] | unknown[s1] | unknown[s2]
    via = (src != pos) & (dst != pos)
    diagonal = (src != s1) & (src != s2)

    def graph(mask, weight):
        return csr_matrix((weight[mask], (src[mask], dst[mask])), shape=(n, n))

    prediction = graph(via, 1. + spec * (.65 + .65 * diagonal))
    certain = graph(via & ~spec, np.ones(len(src), dtype=np.uint8))
    sites = [[goal], np.flatnonzero(c == ord("F")), np.flatnonzero(c == ord("R"))]
    mask = np.array([view.window[1+dy][1+dx] != "#" and view.window[1][1+dx] != "#"
                     and view.window[1+dy][1] != "#" and 0 <= x+dx < w and 0 <= y+dy < h
                     for dx, dy in OFFSETS])
    idx = np.flatnonzero(mask)
    feat = np.zeros((8, VARS), np.float32)
    prior = np.full(8, -10000., np.float32)
    if len(idx) == 0:
        prior[0] = 0.
        return feat, prior
    off = OFFSETS[idx]
    dest = (y + off[:, 1])*w + x + off[:, 0]
    centers = ~expand(unknown.reshape(h, w)) & ~wall.reshape(h, w)
    evid = [(0., 0.)]
    for symbol in "FR":
        if ablate:
            evid.append((0., 0.))
        else:
            evid.append(service_evidence(c.reshape(h, w), pos, src, dst,
                                         centers, symbol, n))

    def distances(matrix, targets, unweighted=False):
        if not len(targets):
            return np.full(len(dest), 10000.)
        vals = dijkstra(matrix, indices=targets, min_only=True, unweighted=unweighted)[dest]
        return np.minimum(10000., vals + 1.)

    routes = []
    for targets in sites:
        predicted = distances(prediction, targets)
        lower = distances(prediction, targets, True)
        upper = distances(certain, targets, True)
        routes.append((predicted, lower, upper))
    goal_len = routes[0][0].min()
    actual = [None, view.fuel_distance, view.repair_distance]
    scores = []
    cols = []
    for k, (est, low, high) in enumerate(routes):
        d = actual[k]
        exists = bool(len(sites[k]))
        closest = min(est)
        delta = np.clip(est - closest, 0, 15)
        allowed = np.zeros(len(idx)) if ablate or d is None else (low <= d).astype(float)
        witness = np.zeros(len(idx)) if ablate or d is None else (high == d).astype(float)
        seen, maybe = evid[k]
        can_target = exists and (k == 0 or bool(d))
        bonus = (np.log2(1 + goal_len) - np.log2(1 + (d or 0)) - 1.15 - 10.*seen
                 - 0.55*maybe if k else 0.)
        gradient = 2.4 * (witness - witness.max()) + 2. * (allowed - allowed.max())
        scores.append(bonus - delta + gradient if can_target else np.full(len(idx), -100.))
        cols += [exists, np.log1p(min(closest, 500))/5, np.minimum(est, 500)/100,
                 delta/4, np.clip(low-low.min(), 0, 10)/4,
                 high < 9999, np.clip(high-low, 0, 40)/20, allowed, witness, seen, maybe,
                 (d or 0)/50, (np.log1p(goal_len)-np.log1p(d or 0))/3]
    before = np.zeros((len(idx), 2)) if view.last_move is None else np.array(view.last_move.value)[None,:]
    back = np.all(off == -before, axis=1) & bool(view.moved)
    direction = np.sign([view.dx, view.dy])
    extent = max(1, max(abs(view.dx), abs(view.dy)))
    vec = np.array([view.dx, view.dy])/extent
    # Локальная открытость и согласование хода с финишем и предшествующей командой.
    cols += [np.all(off != 0, axis=1), off @ vec, off @ direction / 2,
             back, np.all(off == before, axis=1), len(idx)/8,
             np.count_nonzero(c == ord("#"))/max(1, np.count_nonzero(~unknown)),
             np.mean(unknown), len(sites[1])/10, len(sites[2])/10,
             abs(view.dx)/max(1, w), abs(view.dy)/max(1, h),
             np.max(np.stack(scores), axis=0)/4,
             np.clip(scores[0], -10, 10)/4, np.clip(scores[1], -10, 10)/4,
             np.clip(scores[2], -10, 10)/4]
    feat[idx] = np.stack(np.broadcast_arrays(*cols), axis=1)
    prior[idx] = 2. * (np.max(scores, axis=0) - .16 * back)
    return feat, prior


class PhysicalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(VARS, 64), nn.ReLU(), nn.Linear(64, 64),
                                 nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, prior):
        return prior + self.net(features).squeeze(-1)


def load_policy(weights_path):
    net = PhysicalNet()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    net.eval()

    def choose(view):
        features, prior = encode(view)
        with torch.inference_mode():
            action = net(torch.from_numpy(features), torch.from_numpy(prior)).argmax().item()
        return MOVES[action]

    return choose
