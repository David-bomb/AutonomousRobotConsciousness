"""Registered CW00/CW01/CW02 and whole-world material for an external verifier."""

import argparse
from collections import Counter
import itertools
import json
from time import perf_counter

from base86 import DEV, RUNS, append, collection, output, read_bank, replay_history, save, snapshots
from cert86 import independent, verify_pair, window
from world86 import Graph, MODES, Scene, matched, optimal, search


def cases():
    # Hidden squares in these checks are outside the current and (when applicable) previous windows.
    definitions = [
        ("ring", [".....", ".###.", ".###B", ".###.", "....."], (0, 2), [(2, 0), (2, 4)], None, None),
        ("tied_diagonals", ["...F.", "....R", ".....", "....F", "....B"], (1, 1),
         [(4, 0), (3, 2), (3, 3), (2, 4)], None, None),
        ("none_blocked", [".#FR", ".###", "...B"], (0, 0), [(2, 2)], (1, 0), False),
        ("zero_and_B_support", ["F..", ".B.", "..R", "..F"], (0, 0), [(2, 0), (0, 3)], None, None),
        ("B_terminal", ["..B.F", "###.#", "R...."], (0, 0), [(3, 1), (4, 2)], None, None),
        ("previous_window", ["..#..B", "......", "....FR"], (2, 1), [(4, 0), (5, 1)], (1, 0), True),
        ("goal_hidden", [".....B", ".#.###", "...F.R"], (0, 1), [(3, 0), (4, 0)], None, None),
    ]
    for name, grid, pos, unknown, last, moved in definitions:
        rows = [list(line) for line in grid]
        for x, y in unknown:
            rows[y][x] = "?"
        goal = next((line.index("B"), y) for y, line in enumerate(grid) if "B" in line)
        if name == "goal_hidden":
            rows[goal[1]][goal[0]] = "?"
        obs = {"memory": ["".join(line) for line in rows], "window": window(grid, pos), "position": list(pos),
               "dx": goal[0]-pos[0], "dy": goal[1]-pos[1], "fuel_distance": None, "repair_distance": None,
               "last_move": last, "moved": moved}
        measured = independent(obs, grid, goal)[0]
        obs["fuel_distance"], obs["repair_distance"] = measured
        yield name, obs


def addresses(scene):
    pos = scene.obs["position"]
    def key(point):
        return max(abs(point[0]-pos[0]), abs(point[1]-pos[1])), point[1], point[0]
    return [("B", scene.goal_xy)] + [(kind, min(group, key=key))
                                      for kind, group in zip("FR", scene.site_xy) if group]


def exhaustive_check(out):
    rows = []
    for name, obs in cases():
        scene = Scene(obs)
        for label, address in addresses(scene):
            exact = search(scene, address, 0, exhaustive=True)
            expected = {mode: [] for mode in MODES}
            variables = [(x, y) for y, line in enumerate(obs["memory"]) for x, ch in enumerate(line)
                         if ch == "?" and (x, y) != scene.goal_xy]
            if exact["nodes"] != 2 ** len(variables):
                raise AssertionError("incomplete enumeration")
            for assignment in itertools.product(".#", repeat=len(variables)):
                matrix = [list(line) for line in obs["memory"]]
                gx, gy = scene.goal_xy
                matrix[gy][gx] = "B"
                for (xx, yy), char in zip(variables, assignment):
                    matrix[yy][xx] = char
                board = ["".join(line) for line in matrix]
                low = sum(scene.bit(x, y) for y, line in enumerate(board) for x, char in enumerate(line) if char != "#")
                readings, mask, length = independent(obs, board, address)
                graph = Graph(scene, low)
                calculated = graph.first_costs(address)
                if (readings != graph.sensors() or mask != optimal(calculated)
                        or (length not in (0, None) and min(calculated) != length)):
                    raise AssertionError((name, address, board, readings, mask, length, calculated))
                checks = [a == b for a, b in zip(readings, scene.readings)]
                for mode in MODES:
                    if matched(mode, checks):
                        expected[mode].append(mask)
            for mode in MODES:
                summary = exact["modes"][mode]
                if (summary["accepted"] != len(expected[mode]) or
                    summary["distinct_sets"] != sorted(set(expected[mode]) - {0})):
                    raise AssertionError((name, address, mode, summary, expected[mode]))
                verify_pair(obs, address, mode, summary)
            rows.append({"case": name, "address_kind": label, "address": address, "obs": obs, "exact": exact})
    save(out/"exhaustive.json", rows)
    ring = next(row for row in rows if row["case"] == "ring")
    if ring["exact"]["modes"]["both"]["kind"] != "strong":
        raise AssertionError("independent ring example lost")
    train, _, split = collection()
    dev = read_bank(DEV)
    if len(dev) != 100:
        raise ValueError("unexpected dev size")
    save(out/"split.json", {role: [train[i]["name"] for i in role_idx] for role, role_idx in split.items()})
    save(out/"result.json", {"cases": len(set(row["case"] for row in rows)), "address_queries": len(rows),
                             "complete_board_queries": sum(row["exact"]["nodes"] for row in rows),
                             "independent_bfs": "matched", "dev_count": len(dev)})


def percentile(values, fraction):
    return sorted(values)[max(0, int(len(values)*fraction + .999999)-1)]


def panel(tag, out):
    pilot = tag == "CW01"
    train, index, split = collection()
    samples = split["tune" if pilot else "held"]
    totals = Counter()
    times = {n: [] for n in ((2, 4, 8) if pilot else (32,))}
    started = perf_counter()
    for i in samples:
        row = train[i]
        for obs, prefix, history in snapshots(row, index[i]):
            scene = Scene(obs)
            for label, point in addresses(scene):
                for budget, durations in times.items():
                    if scene.w * scene.h > 4096:
                        totals["size_limit"] += 1
                        continue
                    if not pilot and perf_counter()-started >= 1200:
                        totals["time_limit"] += 1
                        continue
                    tic = perf_counter()
                    result = search(scene, point, budget)
                    for mode, value in result["modes"].items():
                        verify_pair(obs, point, mode, value)
                    elapsed = perf_counter()-tic
                    durations.append(elapsed)
                    witness = result["modes"]["both"]
                    audits = [replay_history(row, board, prefix, history) for _, board, _ in witness["pair"]]
                    append(out/"queries.jsonl", {"name": row["name"], "family": row["family"], "prefix": prefix,
                        "address_kind": label, "address": point, "at_address": tuple(obs["position"]) == point,
                        "budget": budget, "seconds": elapsed, "observation": obs, "result": result,
                        "same_history_both": audits})
                    totals["queries"] += 1
                    for mode, value in result["modes"].items():
                        totals[f"{mode}.{value['kind']}"] += 1
                        totals[f"{mode}.no_compatible_board"] += int(value["accepted"] == 0)
                    totals["F_admits_R_rejects"] += int(result["modes"]["F"]["accepted"] > witness["accepted"])
                    totals["R_admits_F_rejects"] += int(result["modes"]["R"]["accepted"] > witness["accepted"])
                    if audits and all(a["same"] for a in audits):
                        totals["same_history."+witness["kind"]] += 1
    timing = {b: {"p50": percentile(v, .5), "p95": percentile(v, .95), "max": max(v)} for b, v in times.items() if v}
    decision = max((b for b, t in timing.items() if t["p95"] <= .020), default=2) if pilot else 32
    save(out/"result.json", {"map_names_planned": [train[i]["name"] for i in samples], "counts": dict(totals),
                             "seconds": perf_counter()-started, "timing_seconds": timing, "budget": decision})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=("CW00r", "CW01", "CW02"))
    args = parser.parse_args()
    out = output(args.tag)
    try:
        if args.tag == "CW00r":
            exhaustive_check(out)
        else:
            panel(args.tag, out)
    except Exception as exc:
        save(out/"failure.json", {"error": repr(exc)})
        raise
