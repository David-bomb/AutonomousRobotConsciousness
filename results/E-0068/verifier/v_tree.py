"""V68-MATH-1. Independent finite-walk oracle. No environment episodes."""
from collections import Counter
from itertools import product
from pathlib import Path
import json


def footprint(point):
    x, y = point
    return {(x + dx, y + dy) for dx, dy in product((-1, 0, 1), repeat=2)
            if 0 <= x + dx < 8 and 0 <= y + dy < 8}


def neighbor_map(roads):
    graph = {}
    for x, y in roads:
        graph[x, y] = set()
        for dx, dy in product((-1, 0, 1), repeat=2):
            candidate = x + dx, y + dy
            if candidate != (x, y) and candidate in roads and (
                    not dx or not dy or ((x + dx, y) in roads and (x, y + dy) in roads)):
                graph[x, y].add(candidate)
    return graph


def connected_parts(graph, points):
    todo = set(points)
    parts = []
    while todo:
        reached = {todo.pop()}
        pending = list(reached)
        while pending:
            more = graph[pending.pop()] & todo
            reached.update(more)
            pending.extend(more)
            todo -= more
        parts.append(sorted(reached))
    return sorted(parts)


def scenario(roads, route, landmarks):
    observed = set().union(*(footprint(p) for p in route))
    published = observed | {p for p, k in landmarks.items() if k in "FR"}
    memory = tuple("".join(landmarks.get((x, y), "." if (x, y) in roads else "#") if (x, y) in published
                           else "?" for x in range(8)) for y in range(8))
    centers = {p for p in roads if p in published and footprint(p) <= published}
    return memory, centers


def endpoint_orders(graph, start, end, previous, landmarks, memory, upper):
    required = {(x, y) for y, row in enumerate(memory) for x, c in enumerate(row) if c not in "?FR"}
    groups = {c: {v for v in graph if c in footprint(v)} for c in required}
    orders = Counter()
    common = None
    minimum = None
    examples = {}

    def visit(path):
        nonlocal minimum, common
        n = len(path) - 1
        if n and path[-2:] == [previous, end]:
            used = set(path)
            if all(used & members for members in groups.values()):
                labels = [landmarks[p] for p in path[1:] if landmarks.get(p) in ("F", "R")]
                last = labels[-1] if labels else "none"
                orders[n, last] += 1
                examples.setdefault((n, last), list(path))
                common = used if common is None else common & used
                minimum = n if minimum is None else min(minimum, n)
        if n < upper:
            for dest in sorted(graph[path[-1]]):
                if landmarks.get(dest) != "B":
                    visit(path + [dest])
    visit([start])
    return dict(minimum=minimum, common_through_bound=sorted(common or []),
                orders=[dict(length=n, last=label, count=k, sample=examples[n, label]) for (n, label), k in sorted(orders.items())],
                upper=upper)


def oracle():
    curve = [(2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2)]
    u_roads = set(curve) | {(4, 1), (4, 0)}
    u_marks = {(4, 0): "B"}
    u_memory, u_centers = scenario(u_roads, curve, u_marks)
    u_graph = neighbor_map(u_centers)
    u_observers = {p for p in u_graph if (3, 2) in footprint(p)}
    left = [(3, 3), (2, 3), (1, 3), (2, 3), (3, 3)]
    right = [(3, 3), (4, 3), (5, 3), (4, 3), (3, 3)]
    paths = [a + b[1:] + [(3, 4)] for a, b in ((left, right), (right, left))]
    t_marks = {(1, 3): "F", (5, 3): "R", (3, 5): "B"}
    t_roads = set(paths[0]) | {(3, 5)}
    t_memory, t_centers = scenario(t_roads, paths[0], t_marks)
    t_graph = neighbor_map(t_centers)
    u = endpoint_orders(u_graph, curve[0], curve[-1], curve[-2], u_marks, u_memory, 8)
    t = endpoint_orders(t_graph, paths[0][0], paths[0][-1], paths[0][-2], t_marks, t_memory, 11)
    components = connected_parts(u_graph, u_observers)
    twin = scenario(t_roads, paths[1], t_marks)
    checked = dict(single_u_tree=set(curve) == u_centers and len(connected_parts(u_graph, u_centers)) == 1,
                   split_group=len(components) == 2 and sorted(map(len, components)) == [2, 2],
                   u_min=u["minimum"] == 6, t_min=t["minimum"] == 9,
                   both_orders={r["last"] for r in t["orders"] if r["length"] == 9} == {"F", "R"},
                   equal_public_geometry=(t_memory, t_centers) == twin,
                   forced_services=all(list(p) in [list(v) for v in t["common_through_bound"]] for p in [(1, 3), (5, 3)]))
    return dict(u=dict(memory=u_memory, centers=sorted(u_centers), observers=components, walks=u),
                t=dict(memory=t_memory, centers=sorted(t_centers), walks=t), tests=checked)


if __name__ == "__main__":
    result = oracle()
    dest = Path(__file__).with_name("V68-MATH-1-oracle.json")
    with dest.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["tests"]))
    raise SystemExit(not all(result["tests"].values()))
