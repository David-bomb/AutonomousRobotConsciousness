"""Перепроверить карты, контрольные поездки и потребность в сервисах."""
import json
import sys
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from maze.datasets import DATA, diverse_levels, geometry
from maze.environment import Environment, Status
from maze.grid import destination, wave
from maze.interface import Move

ARCHIVES = ["results/ARC-dot/source/ARC-stress-100/maps.jsonl",
            "results/E-0007/fresh.jsonl", "results/E-0009/fresh.jsonl"]
FAMILIES = ("rings", "estuaries", "chambers", "trees", "terraces", "mazes", "islands", "caverns", "hubs", "baffles")
MOVES = tuple(Move)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def road_shape(grid):
    """Remove all-wall outer rows/columns before applying the eight symmetries."""
    points = [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c != "#"]
    xs, ys = zip(*points)
    return geometry(tuple(row[min(xs):max(xs)+1] for row in grid[min(ys):max(ys)+1]))


def possible_without(level, disabled, direct, witness_steps):
    """Отключён один тип обслуживания. Второй показатель максимизируем на каждой клетке и фазе времени."""
    fuel_disabled = disabled == "F"
    budget = level.fuel if fuel_disabled else 2 * level.health
    if direct > budget:
        return False
    if witness_steps <= budget:
        return True
    # Without one refill type the total move budget is finite. At a fixed step and
    # position only the largest value of the renewable resource can be relevant.
    frontier = {level.start: level.health if fuel_disabled else level.fuel}
    edges = {}
    remaining_symbol = "R" if fuel_disabled else "F"
    for step in range(1, min(budget, 8 * len(level.grid) * len(level.grid[0])) + 1):
        following = {}
        for p, stock in frontier.items():
            if p not in edges:
                edges[p] = {destination(level.grid, p, move) for move in MOVES}
            after_move = stock - int(not fuel_disabled or step % 2 == 0)
            for target in edges[p]:
                q = p if target is None else target
                if q == level.goal:
                    return True
                updated = 100 if target is not None and level.grid[q[1]][q[0]] == remaining_symbol else after_move
                if updated > following.get(q, 0):
                    following[q] = updated
        frontier = following
    return False


def audit():
    source = DATA / "diverse-100.jsonl"
    rows = [json.loads(s) for s in source.read_bytes().splitlines()]
    levels = diverse_levels()
    witnesses = json.loads((HERE / "witnesses.json").read_bytes())
    archive = [json.loads(s) for path in ARCHIVES for s in (ROOT / path).read_bytes().splitlines()]
    check(len(rows) == len(levels) == 100 and levels.keys() == witnesses.keys(), "Map IDs or witnesses")
    check(Counter(r["family"] for r in rows) == dict.fromkeys(FAMILIES, 10), "Family coverage")
    check(len(archive) == 300, "Archive size")
    previous = {road_shape(r["grid"]) for r in archive}
    sizes, pairs, shapes = set(), set(), set()
    measured = []
    for r in rows:
        name = r["name"]
        level = levels[name]
        grid = level.grid
        w, h = len(grid[0]), len(grid)
        check((w, h) == (r["width"], r["height"]), name + " dimensions")
        sizes.add(tuple(sorted((w, h))))
        shape = road_shape(grid)
        check(geometry(grid) == r["geometry"] and shape not in shapes | previous, name + " geometry")
        shapes.add(shape)
        text = "".join(grid)
        fuel_sites, repair_sites = text.count("F"), text.count("R")
        pairs.add((fuel_sites, repair_sites))
        lengths = {p: d for p, d, _ in wave(grid, [level.start])}
        cells = w * h - text.count("#")
        direct = lengths[level.goal]
        check(cells == len(lengths) and direct == r["direct"], name + " reachability")
        xs, ys = zip(*lengths)
        check(min(xs) <= 1 and min(ys) <= 1 and max(xs) >= w-2 and max(ys) >= h-2, name + " border padding")
        degrees = [sum(q in lengths for q in ((x-1, y), (x+1, y), (x, y-1), (x, y+1))) for x, y in lengths]
        env = Environment(level)
        for command in witnesses[name]:
            check(command in "01234567" and env.status == Status.RUNNING, name + " invalid move")
            env.step(MOVES[int(command)])
            check(env.moved, name + " collision")
        check(env.status == Status.SUCCESS and env.position == level.goal, name + " unfinished")
        free = direct <= min(level.fuel, 2 * level.health)
        fuel_needed = not possible_without(level, "F", direct, env.steps)
        repair_needed = not possible_without(level, "R", direct, env.steps)
        need = ("both" if fuel_needed and repair_needed else "fuel" if fuel_needed else
                "repair" if repair_needed else "none" if free else "either")
        measured.append(dict(name=name, family=r["family"], width=w, height=h, fuel_sites=fuel_sites,
                             repair_sites=repair_sites, cells=cells, road_fraction=round(cells / (w*h), 4),
                             cardinal_dead_ends=degrees.count(1), cardinal_cycles=sum(degrees)//2-cells+1,
                             direct=direct, witness_moves=env.steps,
                             refuels=env.refuels, repairs=env.repairs, service_needed=need))
    check(len(sizes) == 100 and pairs == set(product(range(10), repeat=2)), "Size or service-count coverage")
    for family in FAMILIES:
        group = [r for r in measured if r["family"] == family]
        for field in ("fuel_sites", "repair_sites"):
            check({r[field] for r in group} == set(range(10)), family + " " + field)
    archived_pairs = Counter(("".join(r["grid"]).count("F"), "".join(r["grid"]).count("R")) for r in archive)
    return dict(sha256_lf=sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                archive_counts={f"{f}/{r}": n for (f, r), n in sorted(archived_pairs.items())},
                sizes=len(sizes), geometries=len(shapes), archive_shape_overlap=len(previous & shapes),
                successes=len(measured), count_pairs=len(pairs),
                service_needed=Counter(r["service_needed"] for r in measured), maps=measured)


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
