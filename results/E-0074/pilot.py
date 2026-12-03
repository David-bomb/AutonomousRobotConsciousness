"""P01: независимый от исполнения эпизодов обход ориентированных рёбер."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ports import BlindView, MOVES, OFF, Actor, PortNet, entry, legal, resolve
from maze.grid import destination


def geometry(rows):
    points = [(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == "."]
    return {p: [q for m in MOVES if (q := destination(rows, p, m)) is not None] for p in points}


def orbit(order, first):
    seen = []
    state = first
    while state not in seen:
        seen.append(state)
        u, v = state
        succ = order[v]
        state = (v, succ[(succ.index(u)+1) % len(succ)])
    return seen, state


def main():
    rng = np.random.default_rng(7401)
    graphs = [geometry(("....",)), geometry(("#.#", "...", "#.#"))]
    for _ in range(32):
        n = int(rng.integers(2, 15))
        graph = {i: [] for i in range(n)}
        for v in range(1, n):
            u = int(rng.integers(v))
            graph[u].append(v)
            graph[v].append(u)
        graphs.append(graph)
    checks = []
    for graph in graphs:
        for ports in graph.values():
            rng.shuffle(ports)
        edges = {(u, v) for u, ports in graph.items() for v in ports}
        for e in edges:
            states, end = orbit(graph, e)
            assert end == e and set(states) == edges and len(states) == 2*(len(graph)-1)
        checks.append({"vertices": len(graph), "start_states": len(edges)})
    ring = geometry((".##", "...", ".#.", "..."))
    ring[(0, 1)] = [(0, 2), (1, 1), (0, 0)]
    trapped, end = orbit(ring, ((0, 2), (0, 1)))
    assert end == trapped[0] and len(trapped) == 8 and all(v != (0, 0) for u,v in trapped)
    reverse, _ = orbit(ring, tuple(reversed(end)))
    assert any(v == (0, 0) for u,v in reverse)
    scores = np.zeros((9, 8))
    scores[0, 1] = scores[1, 0] = 4
    ports = (0, 1, 2)
    assert [resolve(scores, ports, ports, i, "independent") for i in (0,1)] == [1,0]
    a = resolve(scores, ports, ports, 0, "cycle")
    b = resolve(scores, ports, ports, a, "cycle")
    assert len({0,a,b}) == 3 and resolve(scores, ports, ports, b, "cycle") == 0
    torch.manual_seed(7401)
    net = PortNet()
    actor = Actor(net, "C", "cycle")
    mem = ("?????", "##.##", "#...#", "##.##", "?????")
    view = BlindView(mem, ("#.#", "...", "#.#"), (2,2), 0,-2,None,None,None,None)
    distant = (".....", *mem[1:])
    def mapping(v):
        return {p:actor.decision(replace(v, moved=True,
                            last_move=MOVES[OFF.index(tuple(-k for k in OFF[p]))]))[0]
                for p in legal(v)}
    base = mapping(view)
    assert mapping(replace(view, memory=distant)) == base
    assert len(set(base.values())) == 4
    at = 0
    visits = []
    while at not in visits:
        visits.append(at)
        at = base[at]
    assert len(visits) == 4
    fresh = Actor(net, "C", "cycle")
    assert fresh.choose(view) == actor.choose(view) == actor.choose(replace(view,moved=False,last_move=MOVES[4]))
    assert actor.decision(replace(view, window=("###","#.#","###")))[0] == 0
    assert legal(replace(view,window=("...","...","..."))) == tuple(range(8))
    assert 4 not in legal(replace(view,window=("...","..#","...")))
    assert entry(replace(view,moved=True,last_move=MOVES[4])) == 6
    result = dict(trees=checks, starts=sum(c["start_states"] for c in checks), ring_orbit=trapped,
                  ring_other_length=len(reverse), star_independent=[0,1,0], star_cycle=[0,a,b,0],
                  finite_fuel={"method":"manual","initial":1,"goal_distance":2,
                               "service":False,"after_first_step":"EMPTY"},
                  invariant_transition=base, diagnostics="passed")
    p = Path(__file__).with_name("P01.json")
    with p.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("P01", len(checks), result["starts"], len(trapped))


if __name__ == "__main__":
    main()

