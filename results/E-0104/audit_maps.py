"""Независимый поиск в ширину и свидетель в штатной среде. Только открытые банки."""
from collections import defaultdict, deque
from hashlib import sha256
import json

from paired import (HERE, REG, BANDS, CourseRide, collect_bank, course, curriculum, digest, read,
                    register, signature)
from maze.interface import Move
from maze.environment import Status

MOVES = tuple(Move)


def legal_edges(grid, point):
    x, y = point

    def free(a, b):
        return 0 <= b < len(grid) and 0 <= a < len(grid[b]) and grid[b][a] != "#"

    wait = False
    for i, move in enumerate(MOVES):
        dx, dy = move.value
        if free(x+dx, y+dy) and free(x+dx, y) and free(x, y+dy):
            yield i, (x+dx, y+dy), grid[y+dy][x+dx]
        elif not wait:
            wait = True
            yield i, point, "."


def witness(env):
    """Breadth first. No distances, heuristic or transition function from the reward solver."""
    level = env.level
    assert env.health_period == 2
    todo = deque([(level.start, level.fuel, level.health, b"")])
    reached = defaultdict(list)
    edges = {}
    while todo:
        p, fuel, health, path = todo.popleft()
        if p == level.goal:
            return path
        d = len(path)
        key = (p, d % 2)
        if d >= env.limit or any(f >= fuel and h >= health for f, h in reached[key]):
            continue
        reached[key].append((fuel, health))
        if p not in edges:
            edges[p] = tuple(legal_edges(level.grid, p))
        for i, q, tile in edges[p]:
            f = 100 if tile == "F" else fuel-1
            h = 100 if tile == "R" else health-(d % 2)
            if tile == "B" or (f > 0 and h > 0):
                todo.append((q, f, h, path + bytes([i])))
    raise ValueError(f"No feasible route for {level.name}")


def task_id(r):
    return sha256(json.dumps(signature(r)[1:], separators=(",", ":")).encode()).hexdigest()


def validate(row):
    ride = CourseRide(course.enriched(row))
    env = ride.env
    path = witness(env)
    assert len(path) == ride.shortest
    for i in path:
        ride.step(i)
    assert env.status is Status.SUCCESS and ride.total == 1 and env.steps == len(path)
    return dict(name=row["name"], shortest=len(path), commands="".join(map(str, path)),
                geometric=course.enriched(row)["shortest"])


def verify_inputs(row):
    from policy_impl import batch, encode
    from dataclasses import replace
    import numpy as np
    ride = CourseRide(row)
    view = ride.view()
    assert not hasattr(view, "fuel") and not hasattr(view, "health")
    assert type(view).observe(replace(ride.env.view, fuel=1, health=1)) == view
    encoded = encode(view)
    cells, _, features = encoded
    grids, _, _ = batch([encoded], "cpu")
    h, w = cells.shape
    assert np.any(cells == 1) and np.all(cells > 0)
    assert not grids[0, h:, :].any() and not grids[0, :, w:].any()
    assert len(view.window) == 3 and len(features) == 83 and len(MOVES) == 8
    for i, d in enumerate((view.fuel_distance, view.repair_distance)):
        assert features[5+2*i] == float(d is not None)
    return dict(map=row["name"], size=[w, h], canvas=list(grids.shape[1:]), unknown_code=1,
                padding=0, features=len(features), moves=len(MOVES), blind_to_resources=True)


def main():
    blocks, archived = curriculum()
    assert archived == read(REG)["plans"]
    bank = collect_bank()
    from audit_splits import shape
    train = [r for _, _, pools in blocks for rows in pools for r in rows]
    # Superset of possible adaptive tasks. No policy or dev result is used to set a radius.
    for r in bank[:200]:
        for d in BANDS:
            if d < 16 or d < r["shortest"]:
                train.append(course.short_map(r, 101976, d) or r)
    sets = {"train":train, "stage":course.bank("stage"), "dev":course.assess_rows("dev")}
    shapes, tasks, answers, counts = {}, {}, {}, {}
    for split, rows in sets.items():
        by_id = {task_id(r):r for r in rows}
        assert not tasks.keys() & by_id.keys()
        layouts = {tuple(r["grid"]) for r in by_id.values()}
        geometry = {shape(g) for g in layouts}
        assert all(not geometry.intersection(other) for other in shapes.values())
        shapes[split] = geometry
        tasks.update(by_id)
        counts[split] = dict(tasks=len(by_id), geometries=len(geometry), layouts=len(layouts))
        print(split, counts[split], flush=True)
        for key, r in by_id.items():
            answer = validate(r)
            answer.update(split=split)
            answers[key] = answer
        counts[split]["detours"] = sum(answers[k]["shortest"] > answers[k]["geometric"] for k in by_id)
        print(split, "checked", len(answers), flush=True)
    view = verify_inputs(bank[0])
    register(HERE/"witnesses.json", answers)
    register(HERE/"banks.json", dict(code=digest(HERE / "audit_maps.py"), registration=digest(REG),
        counts=counts, witness_sha256=digest(HERE/"witnesses.json"), observation=view,
        verified=len(answers), split_overlap=0))


if __name__ == "__main__":
    main()
