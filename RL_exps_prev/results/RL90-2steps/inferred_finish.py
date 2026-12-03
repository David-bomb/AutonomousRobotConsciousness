"""Recover generator-forced roads from public observations and test whole-route certificates."""
import argparse
from collections import Counter
import json
import sys
import numpy as np
from known_finish import solver, source, Board, Trip
from prepare_wave3 import HERE, SURVEY, digest, encode, put
sys.path.insert(0, str(SURVEY))
from generator_bounds import infer

FAMILIES = ("tree", "loops", "rooms")


def recover(i):
    path = SURVEY / "inferred-finish" / f"{i:05}.json"
    path.parent.mkdir(exist_ok=True)
    if path.is_file():
        return
    row = json.loads(source()[i])
    before = json.loads((SURVEY / "late-opportunity-data" / path.name).read_bytes())
    assert row["geometry"] == before["geometry"]
    success = before["base"]["outcome"] == "SUCCESS"
    if success and i % 17:
        return
    b = Board(row)
    trip = Trip(b)
    groups = {}
    for t, a in enumerate(bytes.fromhex(before["base"]["actions"])):
        trip.snapshot()
        groups.setdefault(bytes(trip.memory), []).append((t, trip.p, trip.f, trip.h, a))
        trip.step(a)
    assert trip.status == before["base"]["outcome"]
    points = np.array([*b.points["F"], *b.points["R"], b.goal], np.int32)
    truth = np.frombuffer(b.tiles.encode(), np.uint8) != ord("#")
    actual = row["family"] if row["family"] in FAMILIES else "tree"
    stats = Counter()
    witnesses = {}
    for raw, states in groups.items():
        candidates = {k: infer(raw, b.width, b.height, b.goal, k) for k in FAMILIES}
        allowed = [k for k in FAMILIES if candidates[k] is not None]
        assert actual in allowed
        alternatives = np.stack([np.frombuffer(candidates[k], np.uint8) for k in allowed])
        forced = np.all((alternatives != ord("#")) & (alternatives != ord("?")), axis=0)
        closed = np.all(alternatives == ord("#"), axis=0)
        own = np.frombuffer(candidates[actual], np.uint8)
        assert not np.any(forced & ~truth) and not np.any(closed & truth)
        assert np.all((own != ord("#"))[own != ord("?")] == truth[own != ord("?")])
        shared = np.where(forced, ord("."), ord("?")).astype(np.uint8)
        common = shared.tobytes()
        restrictions = [("public", common), ("family", candidates[actual])]
        queries = np.array([(p, f, h, phase) for _, p, f, h, _ in states for phase in (0, 1)], np.int32)
        stats["graphs"] += 1
        stats["states"] += len(states)
        stats["inferred_road_cells"] += int(np.sum(forced & (np.frombuffer(raw, np.uint8) == ord("?"))))
        for label, memory in restrictions:
            out = np.zeros((len(queries), 2, 9), np.uint8)
            assert solver().station_capacity(memory, b.width, b.height, points, queries, len(queries), 100, out) == 1
            values = out[:, 0, :].reshape(len(states), 2, 9)
            for j, (t, p, f, h, a) in enumerate(states):
                v = values[j]
                both = bool(v[:, 0].all())
                if not v[t % 2, 0] and not both:
                    continue
                stats[label + "_actual"] += int(v[t % 2, 0])
                stats[label + "_both"] += int(both)
                first = np.flatnonzero(v[0, 1:] & v[1, 1:]).tolist()
                stats[label + "_common_first"] += bool(first)
                lost = bool(v[t % 2, 0] and not v[t % 2, 1 + a])
                stats[label + "_lost"] += lost
                for tag, flag in (("actual", True), ("both", both), ("lost", lost)):
                    key = label + "_" + tag
                    if flag and (key not in witnesses or t < witnesses[key]["step"]):
                        witnesses[key] = dict(step=t, position=p, fuel=f, health=h, action=a,
                                              first=first, families=allowed)
    put(path, encode(dict(index=i, geometry=row["geometry"], success=success, stats=stats, first=witnesses)))


def summarize():
    counts = {"success": Counter(), "failure": Counter()}
    files = sorted((SURVEY / "inferred-finish").glob("*.json"))
    for file in files:
        r = json.loads(file.read_bytes())
        total = counts["success" if r["success"] else "failure"]
        total["maps"] += 1
        total.update(r["stats"])
        for key in r["first"]:
            total[key + "_maps"] += 1
    assert counts["failure"]["maps"] == 98
    from pack_selection_runs import archive
    archive("inferred-finish-evidence", files)
    receipt = dict(groups=counts, plan=digest(HERE / "inferred-finish-plan.json"),
                   inference=digest(SURVEY / "generator_bounds.py"), solver=digest(SURVEY / "station_capacity.dll"),
                   archive=digest(HERE / "inferred-finish-evidence.zip"))
    put(SURVEY / "inferred-finish-audit.json", encode(receipt))
    print(counts, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(recover, range(600), chunksize=2):
            pass
    summarize()
