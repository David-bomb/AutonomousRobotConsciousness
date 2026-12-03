"""Парная проверка десяти автоматов E-0010 при замедленном расходе исправности."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
sys.path.insert(0, str(ARCHIVE))
for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

from bench import MOVES, SETS, cases, run_group
from grouped_runs import check_maps
from maze.environment import Environment


def selection(maps):
    snapshot = json.loads((ARCHIVE / "coverage-177-f9836b733c39.json").read_bytes())
    ranking = []
    for name, expected in snapshot["source_sha256_lf"].items():
        raw = (ARCHIVE / f"{name}.jsonl").read_bytes()
        assert sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == expected, name
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == len(maps) and {(r["split"], r["map"]) for r in rows} == maps
        wins = Counter(r["split"] for r in rows if r["status"] == "SUCCESS")
        stress = [wins[s] for s in ("I", "II", "III")]
        ranking.append((-sum(stress), -min(stress), -wins["val"], name))
    return [name for _, _, _, name in sorted(ranking)[:10]]


FIELDS = ("agent", "split", "map", "status", "steps", "refuels", "repairs", "actions_sha256")
CLASSIC_FIELDS = ("status", "steps", "refuels", "repairs")


def measure(agents, case):
    rows = []
    for name, episode in run_group(agents, case, health_period=2):
        rows.append(dict(agent=name, actions_sha256=sha256(episode["actions"].encode()).hexdigest(),
                         **{key: episode[key] for key in FIELDS[1:-1]}))
    return rows


def verify_classic(levels, agents):
    by_map = {case[:2]: case[4] for case in levels}
    verified = {}
    for name in agents:
        for line in (ARCHIVE / f"{name}.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            key = row["split"], row["map"], row["actions"]
            if key not in verified:
                env = Environment(by_map[key[:2]], health_period=1)
                for action in row["actions"]:
                    env.step(MOVES[int(action)])
                verified[key] = env.status.name, env.steps, env.refuels, env.repairs
            assert verified[key] == tuple(row[k] for k in CLASSIC_FIELDS), (name, key[:2])
    print(f"Сверены архивные поездки: {len(levels)*len(agents)}, различных траекторий: {len(verified)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=HERE / "episodes.csv", help="журнал поездок для записи или сверки")
    parser.add_argument("--check", action="store_true", help="сверить полную серию и воспроизвести архивные команды")
    args = parser.parse_args()
    check_maps()
    levels = list(cases())
    assert Environment(levels[0][4]).health_period == 2
    assert Counter(c[0] for c in levels) == {"I": 100, "II": 100, "III": 100, "val": 36}
    maps = {case[:2] for case in levels}
    agents = selection(maps)
    print("Top 10:", ", ".join(agents), flush=True)
    path = args.output
    expected = {(name, *key) for name in agents for key in maps}
    rows = {}
    if path.exists():
        with path.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in FIELDS[:3])
                assert key in expected and key not in rows and len(bytes.fromhex(row["actions_sha256"])) == 32
                assert row["status"] in {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"} and int(row["steps"]) > 0
                rows[key] = row
    if not args.check and rows.keys() != expected:
        with path.open("a", encoding="utf8", newline="") as stream, ProcessPoolExecutor(args.workers) as pool:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            if not stream.tell():
                writer.writeheader()
            jobs = []
            for case in levels:
                missing = [a for a in agents if (a, *case[:2]) not in rows]
                if missing:
                    jobs.append(pool.submit(measure, missing, case))
            for f in as_completed(jobs):
                for row in f.result():
                    key = tuple(row[k] for k in FIELDS[:3])
                    assert key not in rows
                    writer.writerow(row)
                    rows[key] = row
                stream.flush()
                if len(rows) % 100 == 0:
                    print(f"{len(rows)}/{len(expected)}", flush=True)
    assert rows.keys() == expected, f"{len(rows)}/{len(expected)}"
    if args.check:
        verify_classic(levels, agents)
    for agent in agents:
        old = [json.loads(line) for line in (ARCHIVE / f"{agent}.jsonl").read_bytes().splitlines()]
        gains = losses = 0
        before, after = Counter(), Counter()
        for record in old:
            split = record["split"]
            was = record["status"] == "SUCCESS"
            row = rows[agent, split, record["map"]]
            now = row["status"] == "SUCCESS"
            for field in CLASSIC_FIELDS:
                column = "classic_" + field
                if args.check:
                    assert str(row[column]) == str(record[field]), (agent, split, record["map"], column)
                else:
                    row[column] = record[field]
            before[split] += was
            after[split] += now
            if split != "val":
                gains += now and not was
                losses += was and not now
        print(agent, [(before[s], after[s]) for s in SETS], gains, losses)
    if not args.check:
        # У готового журнала стабильный порядок и обе стороны каждой пары.
        complete = path.with_suffix(".tmp")
        with complete.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(*FIELDS, *("classic_" + f for f in CLASSIC_FIELDS)),
                                    lineterminator="\n")
            writer.writeheader()
            for case in levels:
                writer.writerows(rows[agent, *case[:2]] for agent in agents)
        complete.replace(path)


if __name__ == "__main__":
    main()
