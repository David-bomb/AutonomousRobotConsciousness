"""V77-MATH-1. Enumerate physical edge subsets, independently of distance-sum DP."""
from collections import deque
from itertools import combinations
import json
from pathlib import Path

P, T = (1, 2), (5, 2)


def graph(roads):
    edges = []
    for (x, y), (a, b) in combinations(sorted(roads), 2):
        if max(abs(x-a), abs(y-b)) != 1:
            continue
        if x != a and y != b and ((x, b) not in roads or (a, y) not in roads):
            continue
        edges.append(((x, y), (a, b)))
    return edges


def shortest_first(edges, pos, addr):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if addr not in adj:
        return None, set(), {}
    dist = {addr: 0}
    todo = deque([addr])
    while todo:
        a = todo.popleft()
        for b in adj[a]:
            if b not in dist:
                dist[b] = dist[a] + 1
                todo.append(b)
    if pos not in dist:
        return None, set(), dist
    return dist[pos], {a for a in adj[pos] if dist[a] + 1 == dist[pos]}, dist


def exhaustive(edges, p, t, extra=None):
    # Unit prices allow increasing cardinality. Exhaust every subset at the first viable size.
    for size in range(len(edges)+1):
        choices, support, paths = [], set(), set()
        for subset in combinations(edges, size):
            length, first, distances = shortest_first(subset, p, t)
            if length is None or extra is not None and extra not in distances:
                continue
            support.update(first)
            paths.add(length)
            choices.append(subset)
        if choices:
            return dict(cost=size, first=sorted(support), path_lengths=sorted(paths), networks=choices)
    return None


def public_signature(roads, p, t, landmarks):
    x, y = p
    def cell(a, b):
        return landmarks.get((a, b), "B" if (a, b) == t else "." if (a, b) in roads else "#")
    window = ["".join(cell(a, b) for a in range(x-1, x+2)) for b in range(y-1, y+2)]
    memory = ["".join(cell(a, b) if (a,b) in landmarks or max(abs(a-x),abs(b-y)) <= 1 else "?"
                      for a in range(7)) for b in range(6)]
    edges = graph(roads)
    distances = [min((shortest_first(edges,p,loc)[0] for loc in landmarks if landmarks[loc] == kind), default=None)
                 for kind in "FR"]
    return dict(memory=memory, window=window, position=p, dx=t[0]-x, dy=t[1]-y,
                last_move=None, moved=None, fuel_distance=distances[0], repair_distance=distances[1])


def cases():
    ring = {(x, y) for x in range(1,6) for y in range(1,5) if x in (1,5) or y in (1,4)}
    tee = {(3,y) for y in (1,2,3)} | {(x,3) for x in (3,4,5)}
    return dict(ring=(ring, P, T, (3,4)), top_cut=(ring-{(3,1)}, P, T, (1,1)),
                bottom_cut=(ring-{(3,4)}, P, T, (1,1)), branch=(tee, (3,3), (5,3), (3,1)))


def main():
    results = {}
    for name, (roads, p, t, landmark) in cases().items():
        edges = graph(roads)
        results[name] = dict(edges=edges, pos=p, target=t, extra=landmark,
                             independent=exhaustive(edges,p,t), joint=exhaustive(edges,p,t,landmark))
        if name.endswith("_cut"):
            results[name]["public"] = public_signature(roads,p,t,{(1,1):"F", (1,3):"R"})
    r = results["ring"]
    tests = dict(perimeter=len(r["edges"]) == 14, single_short=r["independent"]["first"] == [(1,1)] and r["independent"]["cost"] == 6,
                 joint_long=r["joint"]["first"] == [(1,3)] and r["joint"]["cost"] == 8,
                 side_branch=results["branch"]["joint"]["first"] == [(4,3)],
                 identical_input=results["top_cut"]["public"] == results["bottom_cut"]["public"],
                 opposite_first=(results["top_cut"]["independent"]["first"], results["bottom_cut"]["independent"]["first"])
                                == ([(1,3)], [(1,1)]))
    with Path(__file__).with_name("V77-MATH-1-oracle.json").open("x", encoding="utf-8") as f:
        json.dump(dict(tests=tests, cases=results), f, indent=2)
    print(json.dumps(tests))
    return not all(tests.values())


if __name__ == "__main__":
    raise SystemExit(main())
