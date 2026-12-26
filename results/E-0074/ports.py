"""Детерминированный актор E74. Всё, кроме весов и режима, приходит в BlindView."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018"),
                str(ROOT / "results/E-0021/conditional/guarded")]
from policy import BlindView, MOVES
from maze.grid import destination
from policy_impl import load_policy

OFF = tuple(m.value for m in MOVES)
G05 = ROOT / "results/E-0021/conditional/runs/G05-u12.pt"
INPUT = 9 * 5 + 6 + 2 * 4


def legal(view):
    w = view.window
    return tuple(i for i, (dx, dy) in enumerate(OFF)
                 if "#" not in (w[1+dy][1+dx], w[1][1+dx], w[1+dy][1]))


def entry(view):
    if view.moved and view.last_move is not None:
        dx, dy = view.last_move.value
        return OFF.index((-dx, -dy))
    return 8


def static_features(view):
    h, w = len(view.memory), len(view.memory[0])
    x, y = view.position
    features = [float(c == code) for row in view.window for c in row for code in "#.BFR"]
    features.extend((x/max(w-1, 1), y/max(h-1, 1), view.dx/w, view.dy/h,
                     np.log1p(w)/5, np.log1p(h)/5))
    for symbol, sensor in (("F", view.fuel_distance), ("R", view.repair_distance)):
        sites = ((max(abs(col-x), abs(row-y)), row, col)
                 for row, line in enumerate(view.memory) if symbol in line
                 for col, cell in enumerate(line) if cell == symbol)
        nearest = min(sites, default=None)
        features.extend(((nearest[2]-x)/w if nearest else 0,
                         (nearest[1]-y)/h if nearest else 0,
                         float(sensor is not None), np.log1p(sensor or 0)/5))
    return np.asarray(features, np.float32)


class PortNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(INPUT, 64)
        self.head = nn.Linear(64, 72)

    def forward(self, x):
        return self.head(self.hidden(x).tanh()).unflatten(-1, (9, 8))


@lru_cache(maxsize=256)
def rings(ports):
    # Фиксированный первый элемент устраняет циклические сдвиги.
    orders = np.asarray([(ports[0], *tail) for tail in permutations(ports[1:])],
                        dtype=np.intp)
    return orders, np.roll(orders, -1, axis=1)


def resolve(scores, ports, available, incoming, rule):
    if not available:
        return 0
    if len(available) == 1:
        return available[0]
    if incoming not in ports:
        return max(available, key=lambda a: scores[8, a])
    if rule == "independent":
        return max((a for a in available if a != incoming), key=lambda a: scores[incoming, a])
    order, successors = rings(ports)
    best = order[np.argmax(scores[order, successors].sum(axis=1))]
    start = int(np.flatnonzero(best == incoming)[0])
    return next(int(a) for offset in range(1, len(best)+1)
                if (a := best[(start+offset) % len(best)]) in available)


def retained(view, ports):
    """Проверка компонент известной дороги после удаления текущей вершины."""
    x, y = view.position
    grid = view.memory
    goal = x+view.dx, y+view.dy
    keep = []
    for a in ports:
        dx, dy = OFF[a]
        first = x+dx, y+dy
        todo = [first]
        seen = {view.position, first}
        while todo:
            u, v = todo.pop()
            if ((u, v) == goal or grid[v][u] in "FR" or
                any("?" in line[max(0, u-1):u+2] for line in grid[max(0, v-1):v+2])):
                keep.append(a)
                break
            for move in MOVES:
                nxt = destination(grid, (u, v), move)
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
    return tuple(keep) or ports


class Actor:
    def __init__(self, net, mode, rule):
        if mode not in ("C", "P", "H") or rule not in ("cycle", "independent"):
            raise ValueError((mode, rule))
        self.net = net.eval()
        self.device = net.head.bias.device
        self.mode, self.rule = mode, rule
        self.driver = load_policy(G05) if mode == "H" else None

    @torch.inference_mode()
    def decision(self, view, audit=False):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        ports = legal(view)
        incoming = entry(view)
        options = ports
        base = -1
        gate = False
        if self.mode == "H":
            xx, prior, source, _ = self.driver.inputs(view)
            base = int(self.driver.net(torch.from_numpy(xx), torch.from_numpy(prior)).argmax())
        if self.mode != "C":
            if (view.dx, view.dy) in OFF:
                direct = OFF.index((view.dx, view.dy))
                if direct in ports:
                    return direct, base, 0, False, direct
            if self.mode == "H":
                x, y = view.position
                goal = (y+view.dy)*len(view.memory[0])+x+view.dx
                if source != goal or any(a >= 4 for a in ports):
                    return base, base, 0, False, base
            options = retained(view, ports)
            if self.mode == "H":
                gate = base == incoming or base not in options
                if not gate:
                    return base, base, len(ports)-len(options), False, base
        if len(options) <= 1:
            action = options[0] if options else 0
        else:
            features = torch.from_numpy(static_features(view)).to(self.device)
            scores = self.net(features).cpu().numpy()
            action = resolve(scores, ports, options, incoming, self.rule)
        control = action
        if audit and len(options) > 1:
            opposite = "independent" if self.rule == "cycle" else "cycle"
            control = resolve(scores, ports, options, incoming, opposite)
        return action, base, len(ports)-len(options), gate, control

    def choose(self, view):
        return MOVES[self.decision(view)[0]]

