"""Independent D4 check on synthetic rectangles with index arrays and native physics."""
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BR = HERE.parent
sys.path.insert(0, str(BR))
from actor66 import BlindView, MOVES, Orbit, PERM, choose, initial, transform
from maze.environment import Environment, Status
from maze.levels import Level


def image(array, g):
    return np.rot90(np.fliplr(array) if g >= 4 else array, -(g % 4))


def rows_after(rows, g):
    return tuple("".join(row) for row in image(np.array([list(r) for r in rows]), g))


def locate(ids, ident):
    y, x = np.argwhere(ids == ident)[0]
    return int(x), int(y)


def direction_table():
    labels = np.arange(9).reshape(3, 3)
    result = []
    offsets = [m.value for m in MOVES]
    for g in range(8):
        changed = image(labels, g)
        converted = []
        for dx, dy in offsets:
            x, y = locate(changed, labels[1 + dy, 1 + dx])
            converted.append(offsets.index((x - 1, y - 1)))
        result.append(converted)
    return np.asarray(result)


def expected(v, g, perm):
    height, width = len(v.memory), len(v.memory[0])
    labels = np.arange(height * width).reshape(height, width)
    changed = image(labels, g)
    x, y = v.position
    start = locate(changed, labels[y, x])
    goal = locate(changed, labels[y + v.dy, x + v.dx])
    last = None if v.last_move is None else MOVES[perm[g, MOVES.index(v.last_move)]]
    return BlindView(rows_after(v.memory, g), rows_after(v.window, g), start,
                     goal[0] - start[0], goal[1] - start[1], v.fuel_distance,
                     v.repair_distance, last, v.moved)


def geometry(perm):
    count = 0
    for rows in (("?.FB",), ("R", ".", "B", "?"), ("R?..F", ".#...", "...B?"), ("..?", "F#B", "?..", "R..", "...")):
        h, w = len(rows), len(rows[0])
        b = next((i, j) for j in range(h) for i in range(w) if rows[j][i] == "B")
        for y in range(h):
            for x in range(w):
                win = tuple("".join(rows[j][i] if 0 <= i < w and 0 <= j < h else "#"
                                    for i in range(x - 1, x + 2)) for j in range(y - 1, y + 2))
                for last, moved in [(None, None), *((m, flag) for m in MOVES for flag in (False, True))]:
                    v = BlindView(rows, win, (x, y), b[0] - x, b[1] - y, None, 3, last, moved)
                    for g in range(8):
                        assert transform(v, g) == expected(v, g, perm)
                        count += 1
    return count


def probabilities(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def run():
    perm = direction_table()
    assert np.array_equal(perm, PERM)
    before = ("#######", "#AF.RB#", "#######")
    def start(rows):
        return Environment(Level.parse("\n".join(["synthetic", "20 20", *rows])))
    offsets = [m.value for m in MOVES]
    actions = [offsets.index((0, -1))] + [offsets.index((1, 0))] * 4
    net = initial().eval()
    orbit = Orbit(net)
    max_logit_delta = 0.
    max_probability_delta = 0.
    for g in range(8):
        base, shifted = start(before), start(rows_after(before, g))
        for a in actions:
            v, w = BlindView.observe(base.view), BlindView.observe(shifted.view)
            assert w == expected(v, g, perm)
            z = orbit.combined(v, range(8))
            back = orbit.combined(w, range(8))[perm[g]]
            max_logit_delta = max(max_logit_delta, float(np.max(np.abs(back - z))))
            max_probability_delta = max(max_probability_delta, float(np.max(np.abs(probabilities(back)-probabilities(z)))))
            if np.count_nonzero(z == z.max()) == 1:
                assert perm[g, choose(z)] == choose(orbit.combined(w, range(8)))
            base.step(MOVES[a])
            shifted.step(MOVES[perm[g, a]])
            for key in ("status", "steps", "refuels", "repairs", "health", "fuel"):
                assert getattr(base, key) == getattr(shifted, key)
            assert BlindView.observe(shifted.view) == expected(BlindView.observe(base.view), g, perm)
        assert base.steps == 5 and base.status is Status.SUCCESS and base.refuels == base.repairs == 1
    tie = BlindView(("..B..", "..#..", ".....", "..#..", "....."), (".#.", "...", ".#."),
                    (2, 2), 0, -2, None, None, None, None)
    assert expected(tie, 4, perm) == tie
    tie_scores = orbit.combined(tie, range(8))
    winners = np.flatnonzero(tie_scores == tie_scores.max())
    assert {MOVES[i].value for i in winners} == {(-1, 0), (1, 0)}
    assert choose(tie_scores, 4) == perm[4, choose(tie_scores)] != choose(tie_scores)
    assert np.array_equal(probabilities(tie_scores)[winners], [.5, .5])
    assert max_logit_delta < 1e-5 and max_probability_delta < 1e-5
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    manifest = json.loads((BR/"runs/S00/inputs.json").read_bytes())
    actor_hash = digest(BR/"actor66.py")
    report = dict(geometry_observations=geometry(perm), fields=[f.name for f in fields(BlindView)],
                  action_permutations=64, native_frames=8, native_steps=8*len(actions),
                  exact_services_each=dict(refuels=1,repairs=1), original_tie=choose(tie_scores),
                  reflected_tie=choose(tie_scores,4), tied_probabilities=probabilities(tie_scores)[winners].tolist(),
                  max_logit_delta=max_logit_delta, max_probability_delta=max_probability_delta,
                  actor_sha256=actor_hash, registered_actor_sha256=manifest["code"]["results/E-0066/actor66.py"],
                  source_sha256=digest(Path(__file__)))
    assert report["actor_sha256"] == report["registered_actor_sha256"]
    with (HERE/"S00-independent.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
