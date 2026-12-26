"""V88-MATH-1. Exhaustive finite measure on rasters; no simulation episodes."""
import hashlib
import json
import sys
from collections import deque
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTER = (0, 0, 10, 8)
FRAMES = [(2, 2, 6, 4), (2, 3, 7, 6)]
SIDES = ("top", "right", "bottom", "left")
J_K = [0, Q(1, 4), Q(1, 2), Q(1, 4), 0]


def perimeter(rect):
    l, t, r, b = rect
    return {(x, y) for x in range(l, r + 1) for y in range(t, b + 1)
            if x in (l, r) or y in (t, b)}


def strokes(outer, inner):
    l, t, r, b = outer
    il, it, ir, ib = inner
    xs = range(il, ir + 1)
    ys = range(it, ib + 1)
    return [[{(x, y) for y in range(t, it + 1)} for x in xs],
            [{(x, y) for x in range(ir, r + 1)} for y in ys],
            [{(x, y) for y in range(ib, b + 1)} for x in xs],
            [{(x, y) for x in range(l, il + 1)} for y in ys]]


def fixtures(frame):
    il, it, ir, ib = frame
    forced = [(4, 1), (9, it), (4, 7), (1, it)]
    off = {(x, 1) for x in range(il, ir + 1)} | {(x, 7) for x in range(il, ir + 1)}
    off |= {(1, y) for y in range(it, ib + 1)} | {(9, y) for y in range(it, ib + 1)}
    return {
        "unobserved": (set(), set()),
        "top": ({(4, 1)}, set()),
        "two_top": ({(4, 1), (5, 1)}, set()),
        "wall": (set(), {(4, 1)}),
        "three": (set(forced[:3]), set()),
        "four": (set(forced), set()),
        "none": (set(), off),
        "ambiguous": ({(4, 2)}, set()),
        "corner": ({(il, it)}, set()),
        "outer_wall": (set(), {(0, 0)}),
    }


def enumerate_rasters(outer, frame, events):
    roads = perimeter(outer) | perimeter(frame)
    lines = strokes(outer, frame)
    totals = {law: {name: [Q(0)] * 5 for name in events} for law in ("J", "M")}
    count = 0
    for coordinates in product(*(range(-1, len(line)) for line in lines)):
        selected = [s for s, i in enumerate(coordinates) if i >= 0]
        weight = Q(1)
        grid = roads.copy()
        for side in selected:
            weight /= len(lines[side])
            grid |= lines[side][coordinates[side]]
        k = len(selected)
        weights = {"M": weight / 16, "J": weight * J_K[k] / comb(4, k)}
        for name, (positive, negative) in events.items():
            if positive <= grid and grid.isdisjoint(negative):
                for law, w in weights.items():
                    dest = totals[law][name]
                    dest[0] += w
                    for side in selected:
                        dest[side + 1] += w
        count += 1
    return count, totals


def format_event(values):
    return {"Z": str(values[0]), "marginals": {
        side: str(v / values[0]) if values[0] else None for side, v in zip(SIDES, values[1:])}}


def distances(roads, source):
    distance, q = {source: 0}, deque([source])
    while q:
        x, y = q.popleft()
        for dx, dy in product((-1, 0, 1), repeat=2):
            point = (x + dx, y + dy)
            if point not in distance and {point, (x + dx, y), (x, y + dy)} <= roads:
                distance[point] = distance[x, y] + 1
                q.append(point)
    return distance


def pair():
    sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018")]
    from dataclasses import asdict
    from policy import BlindView
    from maze.environment import Environment
    from maze.levels import Level
    outer, inner = (0, 0, 14, 10), (2, 2, 12, 7)
    start, goal = (7, 0), (7, 2)
    views, routes = [], []
    for top_x in (2, 12):
        road = perimeter(outer) | perimeter(inner) | {(top_x, y) for y in range(3)}
        marks = {start: "A", goal: "B", (6, 0): "F", (8, 0): "R"}
        grid = ["".join(marks.get((x, y), "." if (x, y) in road else "#")
                        for x in range(15)) for y in range(11)]
        native = Environment(Level.parse("\n".join(["two-ring witness", "20 20", *grid])))
        views.append(asdict(BlindView.observe(native.view)))
        d = distances(road, goal)
        moves = [(dx, dy) for dx, dy in product((-1, 0, 1), repeat=2)
                 if {(7 + dx, dy), (7 + dx, 0), (7, dy)} <= road and
                 d[7 + dx, dy] == d[start] - 1]
        routes.append({"top_x": top_x, "distance": d[start], "first": moves})
    assert views[0] == views[1] and [r["first"] for r in routes] == [[(-1, 0)], [(1, 0)]]
    return {"equal": views[0] == views[1], "view": views[0], "routes": routes}


def main():
    all_results = []
    common = ("unobserved", "top", "two_top", "wall", "ambiguous", "outer_wall")
    mixed = {law: {name: [Q(0)] * 5 for name in common} for law in ("J", "M")}
    for frame in FRAMES:
        events = fixtures(frame)
        count, totals = enumerate_rasters(OUTER, frame, events)
        for law, by_event in totals.items():
            assert by_event["unobserved"] == [1, Q(1, 2), Q(1, 2), Q(1, 2), Q(1, 2)]
            width = frame[2] - frame[0] + 1
            assert by_event["top"][2] * width == (Q(5, 24) if law == "J" else Q(1, 4))
            assert by_event["outer_wall"][0] == by_event["two_top"][0] == 0
            assert by_event["none"][0] == (0 if law == "J" else Q(1, 16))
            assert bool(by_event["four"][0]) == (law == "M")
            for name in common:
                mixed[law][name] = [a + b / 2 for a, b in zip(mixed[law][name], by_event[name])]
        all_results.append({"frame": frame, "rasters": count, "events": {
            law: {name: format_event(v) for name, v in by_event.items()} for law, by_event in totals.items()}})
    mixed_events = {law: {n: format_event(v) for n, v in ev.items()} for law, ev in mixed.items()}
    assert mixed_events["J"]["ambiguous"]["Z"] == "13/24"
    result = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "outer": OUTER, "frames": all_results, "mixture": mixed_events, "counterexample": pair()}
    out = HERE / "V88-MATH-1" / "oracle.json"
    out.parent.mkdir(exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("rasters", [r["rasters"] for r in all_results], "routes", result["counterexample"]["routes"])


if __name__ == "__main__":
    main()
