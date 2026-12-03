"""Независимо проверить опубликованные действия и число финишей."""
import argparse
import json
from collections import Counter
from pathlib import Path

from maze.datasets import diverse_levels
from maze.environment import Environment, Status
from maze.interface import Move


def verify(result, diplom):
    rows = result["rows"]
    levels = diverse_levels()
    bank = diplom / "maze/datasets/diverse-100.jsonl"
    families = {r["name"]: r["family"] for r in map(json.loads, bank.read_bytes().splitlines())}
    if len(rows) != 100 or {r["name"] for r in rows} != levels.keys():
        raise ValueError("Повтор, пропуск или другая итоговая карта")
    totals, outcomes, by_family = Counter(), Counter(), Counter()
    for row in rows:
        env = Environment(levels[row["name"]])
        for action in row["moves"]:
            if action not in "01234567" or env.status is not Status.RUNNING:
                raise ValueError(row["name"])
            env.step(tuple(Move)[int(action)])
        observed = (env.status.name, int(env.status is Status.SUCCESS),
                    env.steps, env.refuels, env.repairs)
        reported = tuple(row[k] for k in ("status", "success", "steps", "refuels", "repairs"))
        if (env.status is Status.RUNNING or observed != reported or
                families[row["name"]] != row["family"]):
            raise ValueError(f'Расхождение на {row["name"]}')
        by_family[row["family"]] += observed[1]
        outcomes[env.status.name] += 1
        totals.update(dict(steps=env.steps, refuels=env.refuels, repairs=env.repairs))
    expected = dict(success=outcomes["SUCCESS"], n=len(rows), families=dict(by_family))
    if expected != result["counts"]:
        raise ValueError("Расхождение агрегатов")
    return dict(maps=len(rows), **totals, outcomes=dict(outcomes), families=dict(by_family))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--diplom", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = verify(json.loads(args.result.read_bytes()), args.diplom)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(data)
