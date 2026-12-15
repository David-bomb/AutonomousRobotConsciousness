"""Conditional road samples for the public parallel-separator grammar."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np


def pick(weights, rng):
    cumulative = np.cumsum(weights, dtype=np.float64)
    if not cumulative[-1] > 0:
        raise ValueError("empty conditional support")
    return int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))


@dataclass(frozen=True)
class Gates:
    height: int
    supports: np.ndarray
    intervals: tuple
    remaining: np.ndarray
    count_mass: np.ndarray

    @property
    def evidence(self):
        return float(self.count_mass.sum())

    def sample(self, rng):
        count = 1 + pick(self.count_mass, rng)
        mask = self.remaining.shape[1] - 1
        opened = np.zeros(self.height, dtype=bool)
        for n in range(count - 1, -1, -1):
            event = pick(self.remaining[n, mask & ~self.supports], rng)
            lo, hi = self.intervals[event]
            opened[lo:hi] = True
            mask &= ~int(self.supports[event])
        assert mask == 0
        return opened


@lru_cache(maxsize=16384)
def gate_law(column):
    required = {i:j for j,i in enumerate(i for i,c in enumerate(column) if c not in "?#")}
    if len(required) > 9:
        return None
    height = len(column)
    intervals, supports = [], []
    for lo in range(height):
        for length in (1, 2, 3):
            hi = min(height, lo + length)
            if "#" in column[lo:hi]:
                continue
            intervals.append((lo, hi))
            supports.append(sum(1 << required[i] for i in range(lo, hi) if i in required))
    if not intervals:
        return None
    supports = np.asarray(supports, dtype=np.int64)
    size = 1 << len(required)
    masks = np.arange(size, dtype=np.int64)
    remaining = np.zeros((4,size), dtype=np.int64)
    remaining[0,0] = 1
    unique, mult = np.unique(supports, return_counts=True)
    for n in (1, 2, 3):
        for bits, ways in zip(unique, mult):
            remaining[n] += ways * remaining[n-1, masks & ~bits]
    mass = remaining[1:,-1] * np.array([.5,.25,.25]) / (3. * height) ** np.arange(1,4)
    return Gates(height, supports, tuple(intervals), remaining, mass) if mass.sum() else None


class Layout:
    def __init__(self, rows):
        h, w = rows.shape
        self.shape = (h,w)
        columns = [column.tobytes().decode("ascii") for column in rows.T]
        self.gates = [gate_law(column) for column in columns]
        # A plain column is entirely open. Prefix counts let every gap be checked exactly.
        bad = np.r_[0,np.cumsum(["#" in column for column in columns])]
        self.next = {}
        self.tail = np.zeros(w+7)
        self.tail[w:] = 1.
        self.tail[w-1] = float(bad[w] == bad[w-1])
        def choices(x, offsets, lo):
            stops = x + np.asarray(offsets)
            return self.tail[stops] * (bad[np.minimum(stops,w)] == bad[lo])
        for x in range(w-2,-1,-1):
            q = choices(x, range(3,8), x+1)
            self.next[x] = q
            gates = self.gates[x]
            if gates is not None:
                self.tail[x] = gates.evidence * q.mean()
        self.first = choices(0,range(2,5),0)
        self.evidence = self.first.mean()

    def sample(self,rng):
        h,w = self.shape
        world = np.ones((h,w), dtype=bool)
        x = 2 + pick(self.first,rng)
        while x < w-1:
            world[:,x] = self.gates[x].sample(rng)
            x += 3 + pick(self.next[x],rng)
        return world


def orient(cells, config):
    swap, flipy, flipx = config
    cells = cells.T if swap else cells
    return cells[::-1 if flipy else 1, ::-1 if flipx else 1]


def unorient(cells, config):
    swap, flipy, flipx = config
    cells = cells[::-1 if flipy else 1, ::-1 if flipx else 1]
    return cells.T if swap else cells


@lru_cache(maxsize=48)
def completions(memory, goal):
    cells = np.array([list(r.encode("ascii")) for r in memory],dtype=np.uint8)
    gx,gy = goal
    if cells[gy,gx] == ord("#"):
        return (),()
    cells[gy,gx] = ord("B")
    models, masses = [], []
    for frame, frame_mass in ((0,.77),(1,.23)):
        if frame:
            rim = np.r_[cells[0],cells[-1],cells[:,0],cells[:,-1]]
            if np.any((rim!=ord("#")) & (rim!=ord("?"))):
                continue
        inner = cells[1:-1,1:-1] if frame else cells
        for swap in (False,True):
            z = inner.T if swap else inner
            h,w = z.shape
            if not (14<=w<=48 and 11<=h<=34):
                continue
            if not ((z[:,1:-1]==ord("#")).sum(0)>=3).any():
                continue
            for fy in (False,True):
                for fx in (False,True):
                    config = (swap,fy,fx)
                    model = Layout(orient(inner,config))
                    if model.evidence:
                        models.append((frame,config,model))
                        masses.append(frame_mass*model.evidence/8)
    if not masses:
        return (),()
    rng = np.random.default_rng(67002)
    worlds = []
    for _ in range(12):
        frame,config,model = models[pick(masses,rng)]
        grid = unorient(model.sample(rng),config)
        if frame:
            grid = np.pad(grid,1,constant_values=False)
        if np.any(grid[cells==ord("#")]) or np.any(~grid[(cells!=ord("?")) & (cells!=ord("#"))]):
            raise ValueError("a completion contradicts public evidence")
        worlds.append(grid)
    prob = np.asarray(masses)/sum(masses)
    stats = (len(models)/16, float(prob.max()), min(1.,-np.log(sum(masses))/100),
             float((cells==ord("#")).mean()), float((cells!=ord("?")).mean()))
    return tuple(worlds),stats
