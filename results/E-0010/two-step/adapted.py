"""Парная проверка семи исходных и адаптированных автоматов на одинаковой физике."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path

from top10 import CLASSIC_FIELDS, HERE, MOVES, check_maps, cases, run_group
from maze.environment import Environment
from maze.two_step import STRATEGIES, two_step_controller


def original_rows():
    with (HERE / "episodes.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    wins = defaultdict(Counter)
    for row in rows:
        wins[row["agent"]][row["split"]] += row["status"] == "SUCCESS"

    def rank(name):
        values = [wins[name][s] for s in ("I", "II", "III")]
        return -sum(values), -min(values), -wins[name]["val"], name

    assert sorted(wins, key=rank)[:7] == list(STRATEGIES)
    return {(r["agent"], r["split"], r["map"]): r for r in rows if r["agent"] in STRATEGIES}


def measure(case):
    before = dict(run_group(STRATEGIES, case, health_period=2))
    rows = []
    for name, episode in run_group(STRATEGIES, case, health_period=2, make_controller=two_step_controller):
        initial = before[name]
        row = dict(agent=name, split=episode["split"], map=episode["map"])
        row.update({"before_" + k: initial[k] for k in CLASSIC_FIELDS})
        row["before_actions_sha256"] = sha256(initial["actions"].encode()).hexdigest()
        row.update({k: episode[k] for k in (*CLASSIC_FIELDS, "actions")})
        rows.append(row)
    return rows


def check(path, levels, originals):
    totals = defaultdict(Counter)
    seen = set()
    maps = {c[:2]: c[4] for c in levels}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            name, split, level = key = tuple(row[k] for k in ("agent", "split", "map"))
            assert key not in seen
            seen.add(key)
            baseline = originals[key]
            assert all(row["before_" + k] == baseline[k] for k in (*CLASSIC_FIELDS, "actions_sha256")), key
            env = Environment(maps[split, level])
            for action in row["actions"]:
                env.step(MOVES[int(action)])
            assert (env.status.name, env.steps, env.refuels, env.repairs) == (
                row["status"], int(row["steps"]), int(row["refuels"]), int(row["repairs"])), key
            was, now = row["before_status"] == "SUCCESS", row["status"] == "SUCCESS"
            totals[name][split] += now
            if split != "val":
                totals[name]["gained"] += now and not was
                totals[name]["lost"] += was and not now
    assert seen == originals.keys() == {(n, *m) for n in STRATEGIES for m in maps}
    for name in STRATEGIES:
        print(name, dict(totals[name]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "adapted-episodes.csv")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Число исполнителей должно быть положительным")
    check_maps()
    originals = original_rows()
    levels = list(cases())
    assert Counter(c[0] for c in levels) == {"I": 100, "II": 100, "III": 100, "val": 36}
    assert Environment(levels[0][4]).health_period == 2
    if not args.check:
        staging = args.output.with_suffix(".partial.csv")
        with staging.open("w", encoding="utf8", newline="") as stream, ProcessPoolExecutor(args.workers) as pool:
            writer = None
            for idx, rows in enumerate(pool.map(measure, levels), 1):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                if idx % 10 == 0:
                    stream.flush()
                    print(f"{idx}/{len(levels)}", flush=True)
        check(staging, levels, originals)
        staging.replace(args.output)
    else:
        check(args.output, levels, originals)


if __name__ == "__main__":
    main()
