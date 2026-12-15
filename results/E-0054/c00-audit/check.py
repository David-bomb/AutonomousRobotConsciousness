"""Verify fixed dev command tapes offline. No environment or experiment runner."""
import hashlib
import json
import sys
from collections import Counter, deque
from functools import cache
from itertools import product
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RESULTS = EXP.parent
sys.path[:0] = [str(EXP), str(RESULTS / "E-0018"), str(RESULTS.parent)]
from guard_base import load_policy
from policy import BlindView, MOVES

BASE = RESULTS / "E-0021/conditional/runs"
DEV = RESULTS / "E-0018/data/dev.jsonl"
C00 = EXP / "runs/C00"
ARCH = EXP / "runs/C-ARCH"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    items = [json.loads(line) for line in path.read_bytes().splitlines()]
    indexed = {r["name"]: r for r in items}
    assert len(items) == len(indexed) == 100
    return indexed


def sites(grid, kind):
    return [(x, y) for y, row in enumerate(grid) for x, tile in enumerate(row) if tile == kind]


def tile(grid, x, y):
    if 0 <= y < len(grid) and 0 <= x < len(grid[0]):
        return grid[y][x]
    return "#"


def window(grid, x, y):
    return tuple("".join(tile(grid, xx, yy) for xx in range(x-1, x+2)) for yy in range(y-1, y+2))


def target(grid, position, move):
    x, y = position
    dx, dy = move.value
    if "#" in (tile(grid, x+dx, y+dy), tile(grid, x+dx, y), tile(grid, x, y+dy)):
        return position
    return x+dx, y+dy


def distances(grid, stations):
    distance = dict.fromkeys(stations, 0)
    queue = deque(distance)
    while queue:
        p = queue.popleft()
        for move in MOVES:
            dest = target(grid, p, move)
            if dest not in distance:
                distance[dest] = 1 + distance[p]
                queue.append(dest)
    return distance


def decode(record, tape):
    raw = record["grid"]
    pos, = sites(raw, "A")
    goal, = sites(raw, "B")
    grid = tuple(row.replace("A", ".") for row in raw)
    fs, rs = (distances(grid, sites(grid, kind)) for kind in "FR")
    memory = [[c if c in "FR" else "?" for c in row] for row in grid]
    fuel, health = record["fuel"], record["health"]
    fills = repairs = 0
    last = moved = None
    status = "RUNNING"
    states = []
    for t in range(len(tape) + 1):
        x, y = pos
        for yy in range(max(0, y-1), min(len(grid), y+2)):
            for xx in range(max(0, x-1), min(len(grid[0]), x+2)):
                memory[yy][xx] = grid[yy][xx]
        states.append(BlindView(tuple(map("".join, memory)), window(grid, x, y), pos,
                                goal[0]-x, goal[1]-y, fs.get(pos), rs.get(pos), last, moved))
        if t == len(tape):
            break
        assert status == "RUNNING"
        last = MOVES[int(tape[t])]
        nxt = target(grid, pos, last)
        moved = nxt != pos
        pos = nxt
        fuel -= 1
        health -= (t + 1) % 2 == 0
        cell = tile(grid, *pos)
        if moved and cell == "F":
            fuel = 100
            fills += 1
        if moved and cell == "R":
            health = 100
            repairs += 1
        if pos == goal:
            status = "SUCCESS"
        elif fuel == 0:
            status = "EMPTY"
        elif health == 0:
            status = "BROKEN"
        elif t + 1 == 8 * len(grid) * len(grid[0]):
            status = "LIMIT"
    assert status != "RUNNING"
    return states, (status, fills, repairs)


def first_repeat(states):
    seen = {}
    for t, v in enumerate(states[:-1]):
        if v in seen:
            return dict(start=seen[v], repeat=t, period=t-seen[v])
        seen[v] = t


def readings(old, pos, stations):
    if pos in stations:
        return [0] if old in (0, 1) else []
    if old is None:
        return [None]
    return [d for d in (old-1, old, old+1) if d > 0 and
            any(max(abs(pos[0]-x), abs(pos[1]-y)) <= d for x, y in stations)]


def graph(root, action, addresses):
    fuel, repair = addresses
    gx, gy = root.position[0] + root.dx, root.position[1] + root.dy
    seen = {root}
    todo = deque([root])
    edges = {}
    while todo:
        v = todo.popleft()
        move = action(v)
        pos = target(root.memory, v.position, move)
        local = window(root.memory, *pos)
        if pos == (gx, gy) or any("?" in line for line in local):
            return None
        if pos == root.position:
            sensors = [(root.fuel_distance, root.repair_distance)]
        elif pos == v.position:
            sensors = [(v.fuel_distance, v.repair_distance)]
        else:
            sensors = list(product(readings(v.fuel_distance, pos, fuel), readings(v.repair_distance, pos, repair)))
        if not sensors:
            return None
        children = {BlindView(root.memory, local, pos, gx-pos[0], gy-pos[1], f, r, move, pos != v.position)
                    for f, r in sensors}
        edges[v] = move, children
        for child in children - seen:
            seen.add(child)
            if len(seen) > 48:
                return None
            todo.append(child)
    return edges


def audit_certificates(states, tape, actor):
    action = cache(actor)
    addresses = cache(lambda m: tuple(sites(m, kind) for kind in "FR"))
    graphs = {}
    stamps = []
    first = {}
    for t, (v, digit) in enumerate(zip(states, tape)):
        assert action(v) == MOVES[int(digit)]
        if v not in graphs:
            graphs[v] = graph(v, action, addresses(v.memory))
        if graphs[v]:
            stamps.append([t, len(graphs[v])])
            first.setdefault(v, t)
    unique_edges = 0
    for root, t in first.items():
        # A later occurrence of this exact root has a suffix of the same tape.
        used = set()
        for j in range(t, len(tape)):
            v, nxt = states[j:j+2]
            move, children = graphs[root][v]
            assert move == MOVES[int(tape[j])] and nxt in children
            assert nxt.memory == root.memory and (nxt.dx, nxt.dy) != (0, 0)
            used.add((v, move, nxt))
        unique_edges += len(used)
    return dict(stamps=stamps, distinct_roots=len(first), edges_by_root=unique_edges,
                physical_steps_after_first=len(tape)-stamps[0][0] if stamps else 0)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ref = BASE / "G05-u12-dev.jsonl"
    weights = BASE / "dagger-frozen.pt"
    manifest = json.loads((C00 / "inputs.json").read_bytes())
    paths = [DEV, ref, weights, *(EXP / name for name in manifest["code"])]
    for p in paths:
        assert digest(p) == (manifest["code"] | manifest["files"])[p.name], p
    actor = load_policy(weights)
    reference, census, observed, dev = map(rows, (ref, ARCH / "episodes.jsonl", C00 / "g05.jsonl", DEV))
    assert reference.keys() == census.keys() == observed.keys() == dev.keys()
    assert list(observed) == list(dev) == list(census)
    checks = []
    for name, row in dev.items():
        rec, old, arch = observed[name], reference[name], census[name]
        assert all(rec[k] == old[k] for k in ("family","steps","status","success","moves","refuels","repairs")), name
        tape = old["moves"]
        assert len(tape) == rec["steps"] == sum(rec["causes"].values()) and rec["changed"] == 0
        assert rec["causes"].get("closed", 0) == rec["certified"]
        assert rec["family"] == row["family"] and rec["success"] == int(rec["status"] == "SUCCESS")
        states, end = decode(row, tape)
        assert end == (rec["status"], rec["refuels"], rec["repairs"]), name
        repeat = first_repeat(states)
        assert arch == dict(name=name, family=row["family"], steps=len(tape), status=end[0], first=repeat)
        entry = dict(name=name, steps=len(tape), status=end[0], first_repeat=repeat, certified=rec["certified"])
        if rec["certified"]:
            proof = audit_certificates(states, tape, actor)
            assert end[0] != "SUCCESS" and len(proof["stamps"]) == rec["certified"], name
            assert proof["stamps"][0] == rec["first_certificate"], name
            assert proof["edges_by_root"] == rec["independent_suffix_edges"], name
            entry["proof"] = proof
        else:
            assert rec["first_certificate"] is None
        checks.append(entry)
    paths.extend([C00/"g05.jsonl", C00/"inputs.json", C00/"scores.jsonl", ARCH/"episodes.jsonl",
                  ARCH/"result.json", EXP/"runs/C-MATH/result.json", Path(__file__)])
    result = dict(sha256={p.name if p.parent == HERE else str(p.relative_to(RESULTS)): digest(p) for p in paths},
                  maps=len(checks), commands=sum(r["steps"] for r in checks),
                  stops=dict(Counter(r["status"] for r in checks)), records=checks)
    (HERE/"checked.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
