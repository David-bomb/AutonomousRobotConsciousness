"""Проверка закреплённого автомата E-0017 на diverse v2 и повтор его команд."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from maze.datasets import DATA, diverse_levels
from maze.environment import Environment, Status
from maze.interface import Move
from maze.runner import advance
from maze.two_step import two_step_controller

BANK_SHA = "76ade35e9e76a6e03f7fc053aa2eb3d037c9a7c4c8d4d95f2eac10b41de36990"
AGENT = "junction-spare"
MOVES = tuple(Move)


def final_state(env):
    return dict(status=env.status.name, steps=env.steps, position=list(env.position),
                fuel=env.fuel, health=env.health, refuels=env.refuels, repairs=env.repairs)


def drive(job):
    name, family, level = job
    env = Environment(level)
    bot = two_step_controller(AGENT)
    actions = []
    error = None
    try:
        while env.status == Status.RUNNING:
            advance(env, bot)
            actions.append(str(MOVES.index(env.last_move)))
    except Exception:
        error = traceback.format_exc()
    result = dict(name=name, family=family, outcome="ERROR" if error else env.status.name,
                  initial_fuel=level.fuel, initial_health=level.health, limit=env.limit,
                  final=final_state(env), actions="".join(actions))
    if error:
        result["error"] = error
    return result


def replay(levels, records):
    by_name = {r["name"]: r for r in records}
    if len(records) != 100 or by_name.keys() != levels.keys():
        raise ValueError("Incomplete bank or duplicate map")
    for name, level in levels.items():
        row = by_name[name]
        env = Environment(level)
        for action in row["actions"]:
            env.step(MOVES[int(action)])
        if (env.limit != row["limit"] or final_state(env) != row["final"]
                or (row["outcome"] == "SUCCESS") != (env.position == level.goal)):
            raise ValueError(f"Replay mismatch: {name}")
    return [by_name[name] for name in levels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="новый файл JSONL для всех поездок")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    data = (DATA / "diverse-100.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != BANK_SHA:
        raise ValueError("Expected diverse v2 with the mazes family")
    levels = diverse_levels()
    if args.replay_only:
        rows = [json.loads(s) for s in args.output.read_bytes().splitlines()]
    else:
        rows = []
        jobs = [(r["name"], r["family"], levels[r["name"]]) for r in map(json.loads, data.splitlines())]
        # Larger fields start first so their planning work overlaps shorter trips.
        jobs.sort(key=lambda j: len(j[2].grid) * len(j[2].grid[0]), reverse=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
                for row in pool.imap_unordered(drive, jobs):
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    rows.append(row)
                    if len(rows) % 10 == 0 or row["outcome"] == "ERROR":
                        print(len(rows), row["name"], row["outcome"], flush=True)
    rows = replay(levels, rows)
    print("Replay OK", len(rows), dict(Counter(r["outcome"] for r in rows)), flush=True)


if __name__ == "__main__":
    main()
