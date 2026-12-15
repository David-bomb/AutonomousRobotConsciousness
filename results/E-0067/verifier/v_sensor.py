"""V-SENSOR-1. Observe the actual policy encoder with two fixed geometries."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v_math import distances as bfs, neighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import BlindView, MOVES, Policy, environment, initial
import policy_impl


START, GOAL = (3, 5), (6, 5)
W, H = 15, 11


def shape(y_gate=None):
    domain = {(x, y) for x in range(W) for y in range(H)}
    if y_gate is None:
        border = {(x, y) for x, y in domain if (
            4 <= x <= 8 and y in (1, 9) or 1 <= y <= 9 and x in (4, 8))}
        return domain - (border - {(4, 8)})
    return {(x, y) for x, y in domain if (x != 4 or y == y_gate) and (x != 9 or y == 5)}


def view(roads, markers):
    symbols = {START: "A", GOAL: "B", **markers}
    grid = ["".join(symbols.get((x, y), "." if (x, y) in roads else "#") for x in range(W)) for y in range(H)]
    return BlindView.observe(environment(dict(name="synthetic", fuel=40, health=40, grid=grid)).view)


def main():
    specs = dict(local={(2, 5): "F", (3, 6): "R"}, informative_r={(2, 5): "F", (5, 1): "R"},
                 informative_f={(2, 5): "R", (5, 1): "F"}, multi={(2, 5): "F", (5, 1): "R", (3, 6): "R"},
                 absent={})
    roads = [shape(1), shape(9)]
    worlds = tuple(np.array([[(x, y) in r for x in range(W)] for y in range(H)]) for r in roads)
    stats = (.125, .5, .25, .1, .2)
    actor = Policy(initial())
    base_inputs = actor.base.inputs

    def fixed_target(v):
        x, base, original, _ = base_inputs(v)
        return x, base, original, GOAL[0] + W * GOAL[1]

    results = []
    for tag, markers in specs.items():
        views = [view(r, markers) for r in roads]
        fields = [bfs(r, GOAL) for r in roads]
        expected_readings = [
            [min((bfs(r, START)[p] for p, k in markers.items() if k == kind), default=None) for kind in "FR"]
            for r in roads]
        for i, current in enumerate(views):
            per_move = []
            raw = {}
            tests = [current.memory == views[1-i].memory, current.window == views[1-i].window,
                     list((current.fuel_distance, current.repair_distance)) == expected_readings[i]]
            target_diffs = ({"fuel_distance"} if tag == "informative_f" else
                            {"repair_distance"} if tag == "informative_r" else set())
            actual_diffs = {k for k in current.__dataclass_fields__ if getattr(current, k) != getattr(views[1-i], k)}
            tests.append(actual_diffs == target_diffs)
            errors = np.array([sum(abs(x-y) for x, y in zip(pair, expected_readings[i]) if x is not None)
                               for pair in expected_readings])
            weights = np.exp(-errors / 2)
            weights /= weights.sum()
            policy_impl.distances.cache_clear()
            with patch.object(policy_impl, "completions", return_value=(worlds, stats)), patch.object(actor.base, "inputs", fixed_target):
                for equal in (False, True):
                    features, score, target = actor.inputs(current, equal)
                    raw[str(equal)] = features.tolist()
                    mix = np.array([.5, .5]) if equal else weights
                    confidence = ([0., 0., .5, 0.] if equal else
                                  [(errors == 0).mean(), min(1., errors.min() / 20), weights.max(), (errors <= 2).mean()])
                    tests.extend([np.allclose(features[:, 5:9], confidence, rtol=0, atol=1e-6),
                                  target == GOAL[0] + W * GOAL[1]])
                    for j, move in enumerate(MOVES):
                        dx, dy = move.value
                        q = START[0] + dx, START[1] + dy
                        if q not in neighbors(roads[i], START):
                            continue
                        diff = np.array([1 + field[q] - field[START] for field in fields])
                        optimal = diff == 0
                        expect = [optimal.mean(), diff.mean()/2, mix @ optimal, mix @ diff/2]
                        per_move.append([equal, move.name, expect, features[j, 9:13].tolist()])
                        tests.append(np.allclose(expect, features[j, 9:13], rtol=0, atol=1e-6))
            results.append(dict(tag=tag, open_y=(1, 9)[i], readings=expected_readings[i],
                                input_differences=sorted(actual_diffs), errors=errors.tolist(),
                                weights=weights.tolist(), all_pass=bool(all(tests)), features=raw, comparisons=per_move))
    policy_impl.distances.cache_clear()
    room, baffled = view(shape(), specs["local"]), view(roads[0], specs["local"])
    sample, support = policy_impl.completions(room.memory, GOAL)
    x, _, target = actor.inputs(room)
    false_positive = dict(equal_blindview=room == baffled, worlds=len(sample), stats=support,
                          encoder_active=x is not None, actual_target=int(target))
    out = dict(cases=results, room=false_positive, all_pass=bool(all(r["all_pass"] for r in results)
               and room == baffled and sample and x is not None),
               hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(policy_impl.__file__))})
    with (HERE / "V-SENSOR-1.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "cases"}))
    return not out["all_pass"]


if __name__ == "__main__":
    sys.exit(main())
