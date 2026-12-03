"""Test each fuel-loss certificate before revealing real successors or terminal outcomes."""
import argparse
from collections import Counter, defaultdict
import json
import random
import sys
from hashlib import sha256

import torch

from clone_wave4 import HERE, MOVES, SOURCE, env_for
from closed_loop_proof import certificate, context, ranges, windows
from late_opportunities import advance


def selection(rows):
    failures = json.loads((HERE / "failure-gradients.json").read_bytes())["maps"]
    by_tier = defaultdict(list)
    negative = {r["index"] for r in failures}
    for i in range(600):
        if i not in negative:
            by_tier[rows[i]["tier"]].append(i)
    rng = random.Random(29113116)
    for ids in by_tier.values():
        rng.shuffle(ids)
    return [(f["index"], by_tier[f["tier"]].pop(), f) for f in failures]


def audit(i, row, target, success):
    record = json.loads((HERE / "late-opportunity-data" / f"{i:05}.json").read_bytes())
    assert (record["base"]["outcome"] == "SUCCESS") == success
    trace = bytes.fromhex(record["base"]["actions"])
    target_t = target["step"]
    if success:
        env = env_for(row)
        candidates = []
        for t, a in enumerate(trace):
            v = env.view
            error = abs(v.fuel-v.fuel_distance-target["slack"][0]) + .25*abs(v.fuel_distance-target["gauge"][0])
            candidates.append((error, abs(t-target["step"]), t))
            env.step(MOVES[a])
        target_t = min(candidates)[2]
    env = env_for(row)
    pair = (None,None)
    out = []
    for t, a in enumerate(trace[:target_t+1]):
        if t < target_t-3:
            pair = advance(env, a)
            continue
        v = env.view
        now = v.fuel_distance, v.repair_distance
        first = certificate(v, pair, a, 1)
        future = first or certificate(v, pair, a, 4)
        assert not (success and future), (i, t)
        q, goal, prev, moved, fuel, health = context(v, pair, a, t%2)
        f, r, _ = ranges(v.memory, v.position, prev, q, goal, now, pair)
        possible = windows(v.memory, q, goal, 2)
        old = pair
        pair = advance(env, a)
        next_v = env.view
        assert (next_v.position, next_v.moved, next_v.fuel, next_v.health) == (q, moved, fuel, health)
        assert next_v.fuel_distance in f and next_v.repair_distance in r
        full = ranges(row["grid"] if isinstance(row["grid"], tuple) else tuple(row["grid"]),
                      v.position, prev, q, goal, now, old)
        assert full[:2] == ((next_v.fuel_distance,), (next_v.repair_distance,))
        if possible is not None:
            assert (next_v.memory, next_v.window) in possible
            ff, rr, _ = ranges(next_v.memory, v.position, prev, q, goal, now, old)
            assert next_v.fuel_distance in ff and next_v.repair_distance in rr
        out.append(dict(t=t, before=target_t-t, direct=first, lookahead=future,
                        windows=None if possible is None else len(possible),
                        possible=[len(f),len(r)], actual=[next_v.fuel_distance,next_v.repair_distance]))
    return dict(index=i, geometry=row["geometry"], success=success, t=target_t, checks=out)


def main(begin, end):
    rows = [json.loads(line) for line in SOURCE.read_bytes().splitlines()[:600]]
    tasks = selection(rows)
    folder = HERE / "closed-loop-training"
    folder.mkdir(exist_ok=True)
    for j, (fail, matched, spec) in enumerate(tasks[begin:end], begin):
        path = folder / f"{j:03}.json"
        if path.exists():
            continue
        result = [audit(fail, rows[fail], spec, False), audit(matched, rows[matched], spec, True)]
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(result, separators=(",",":")), encoding="utf8")
        temp.replace(path)
        if (j+1-begin) % 10 == 0:
            print(j+1, flush=True)


def report():
    counts = Counter()
    for j in range(98):
        path = HERE / "closed-loop-training" / f"{j:03}.json"
        fail, success = json.loads(path.read_bytes())
        for r in (fail, success):
            counts["actual_successors_checked"] += len(r["checks"])
            counts["window_sets_checked"] += sum(x["windows"] is not None for x in r["checks"])
        for arm in ("direct", "lookahead"):
            checks = fail["checks"]
            counts[arm+"_at_last"] += checks[-1][arm]
            counts[arm+"_any_earlier"] += any(x[arm] for x in checks[:-1])
            counts[arm+"_any"] += any(x[arm] for x in checks)
            counts[arm+"_success_maps_rejected"] += any(x[arm] for x in success["checks"])
        counts["added_maps"] += any(x["lookahead"] for x in fail["checks"]) and not any(x["direct"] for x in fail["checks"])
    sys.path.insert(0, str(HERE.parent))
    from pack_selection_runs import archive
    archive("closed-loop-diagnostic", (HERE/"closed-loop-training").glob("*.json"))
    out = dict(paired_maps=98, counts=counts,
               archive=sha256((HERE.parent/"closed-loop-diagnostic.zip").read_bytes()).hexdigest(),
               native=sha256((HERE/"next_readings.dll").read_bytes()).hexdigest())
    (HERE / "closed-loop-audit.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bounds", type=int, nargs="*")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.bounds:
        lo, hi = args.bounds
        assert 0 <= lo < hi <= 98
        main(lo, hi)
    else:
        report()
