"""V-MATH-1. Compare physical-world probabilities to direct generation."""
from collections import Counter, deque
from functools import reduce
from hashlib import sha256
from itertools import product
import json
import operator
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import separators


def openings(height):
    events = [frozenset(range(start, min(start + length, height)))
              for start in range(height) for length in (1, 2, 3)]
    weights = Counter()
    for count, proportion in enumerate((2, 1, 1), 1):
        scale = proportion * len(events) ** (3 - count)
        for choices in product(events, repeat=count):
            weights[reduce(operator.or_, choices)] += scale
    return {gate: n / sum(weights.values()) for gate, n in weights.items()}


def columns():
    cases = []
    for height in range(1, 6):
        law = openings(height)
        for letters in product("?.#", repeat=height):
            pattern = "".join(letters)
            expected = sum(p for gate, p in law.items() if all(
                c == "?" or (c == ".") == (j in gate) for j, c in enumerate(pattern)))
            model = separators.gate_law(pattern)
            cases.append((pattern, expected, model.evidence if model else 0.))
    return cases


def separator_positions(width, first, positions=(), mass=1/3):
    if first >= width - 1:
        yield positions, mass
    else:
        for delta in range(3, 8):
            yield from separator_positions(width, first + delta, positions + (first,), mass / 5)


def geometry():
    height, width = 3, 10
    gate_probs = openings(height)
    sequences = Counter()
    for first in (2, 3, 4):
        for positions, mass in separator_positions(width, first):
            sequences[positions] += mass
    worlds = Counter()
    for positions, mass in sequences.items():
        for gates in product(gate_probs, repeat=len(positions)):
            probability = mass
            cells = np.full((height, width), ord("."), dtype=np.uint8)
            for x, gate in zip(positions, gates):
                probability *= gate_probs[gate]
                for y in range(height):
                    if y not in gate:
                        cells[y, x] = ord("#")
            worlds[cells.tobytes()] += probability
    return worlds


def layouts():
    worlds = geometry()
    pattern = np.full((3, 10), ord("?"), np.uint8)
    pattern[:, 3] = list(b"#?.")
    pattern[2, 6] = ord("#")
    pattern[0, 8] = ord(".")
    conditional = {}
    full_masses = []
    for key, probability in worlds.items():
        cells = np.frombuffer(key, np.uint8).reshape(pattern.shape)
        full_masses.append((key.decode(), probability, separators.Layout(cells).evidence))
        if np.all((pattern == ord("?")) | (cells == pattern)):
            conditional[key] = probability
    evidence = sum(conditional.values())
    model = separators.Layout(pattern)
    peak = max(conditional, key=conditional.get)
    samples = Counter()
    rng = np.random.default_rng(67061)
    for _ in range(16000):
        grid = model.sample(rng)
        samples[np.where(grid, ord("."), ord("#")).astype(np.uint8).tobytes()] += 1
    comparisons = []
    for i in range(pattern.size):
        exact = sum(p for key, p in conditional.items() if key[i] == ord(".")) / evidence
        observed = sum(n for key, n in samples.items() if key[i] == ord(".")) / 16000
        comparisons.append((exact, observed))
    return dict(shape=[3, 10], worlds=full_masses, partial=pattern.tobytes().decode(),
                total=sum(worlds.values()), evidence=[evidence, model.evidence],
                marginals=comparisons, peak=[peak.decode(), conditional[peak] / evidence, samples[peak] / 16000],
                draws={k.decode(): n for k, n in samples.items()},
                outside_support=sum(n for k, n in samples.items() if k not in conditional))


def neighbors(roads, point):
    x, y = point
    for dx, dy in product((-1, 0, 1), repeat=2):
        if dx == dy == 0:
            continue
        q = x + dx, y + dy
        if q in roads and (not dx or not dy or ((x + dx, y) in roads and (x, y + dy) in roads)):
            yield q


def distances(roads, start):
    wave = deque([start])
    length = {start: 0}
    while wave:
        p = wave.popleft()
        for q in neighbors(roads, p):
            if q not in length:
                wave.append(q)
                length[q] = length[p] + 1
    return length


def twins():
    start, goal = (3, 5), (6, 5)
    markers = dict(original=([(2, 5)], [(3, 6)]), repair=([(2, 5)], [(5, 1)]),
                   fuel=([(5, 1)], [(2, 5)]), multi=([(5, 1), (2, 5)], []))
    rows = []
    for y_open in (1, 9):
        roads = {(x, y) for x in range(15) for y in range(11)
                 if (x != 4 or y == y_open) and (x != 9 or y == 5)}
        ds, reverse = distances(roads, start), distances(roads, goal)
        steps = [(x - start[0], y - start[1]) for x, y in neighbors(roads, start)
                 if reverse[x, y] + 1 == reverse[start]]
        readings = {k: [min((ds[p] for p in sites), default=None) for sites in pair]
                    for k, pair in markers.items()}
        rows.append(dict(open_y=y_open, first=steps, goal_distance=ds[goal], readings=readings))
    return rows


def main():
    begin = time.perf_counter()
    col = columns()
    layout = layouts()
    twin = twins()
    a, b = [v["readings"] for v in twin]
    tests = dict(
        columns=max(abs(p - q) for _, p, q in col) <= 1e-12,
        normalization=abs(layout["total"] - 1) <= 1e-12,
        world_masses=max(abs(p - q) for _, p, q in layout["worlds"]) <= 1e-12,
        partial=abs(operator.sub(*layout["evidence"])) <= 1e-12,
        support=layout["outside_support"] == 0,
        cell_marginals=max(abs(p - q) for p, q in layout["marginals"]) <= .025,
        modal_world=abs(operator.sub(*layout["peak"][1:])) <= .025,
        ambiguous=a["original"] == b["original"] == [1, 1] and
                  all(y == -1 for _, y in twin[0]["first"]) and all(y == 1 for _, y in twin[1]["first"]),
        repair=a["repair"][0] == b["repair"][0] and a["repair"][1] < b["repair"][1],
        fuel=a["fuel"][1] == b["fuel"][1] and a["fuel"][0] < b["fuel"][0],
        multi_and_missing=a["multi"] == b["multi"] == [1, None],
        one_diagonal_support=(1, 1) not in neighbors({(0, 0), (1, 0), (1, 1)}, (0, 0)),
    )
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__), Path(separators.__file__), HERE.parents[1] / "E-0018/data/generate.py")}
    tests = {key: bool(value) for key, value in tests.items()}
    out = dict(python=platform.python_version(), numpy=np.__version__, hashes=hashes, seed=67061,
               seconds=time.perf_counter() - begin, tests=tests, columns=col, layout=layout, twins=twin)
    with (HERE / "V-MATH-1.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(tests=tests, columns=len(col), worlds=len(layout["worlds"]), twins=twin,
                          peak=layout["peak"], evidence=layout["evidence"], hashes=hashes)))
    return not all(tests.values())


if __name__ == "__main__":
    sys.exit(main())
