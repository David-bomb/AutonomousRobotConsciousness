"""Locate handover on original development actions using the unchanged physics."""
from pathlib import Path
import json
import os
import sys
from collections import Counter
from importlib import import_module

HERE = Path(__file__).resolve().parent
installed=HERE.parents[2]
ROOT=Path(os.environ.get("DIPLOM_ROOT",installed if (installed/"maze/environment.py").is_file() else "C:/Users/David/University/Diplom"))
sys.path.insert(0, str(ROOT))
from maze.interface import Move
from maze.environment import Environment, Status
from maze.levels import Level

MOVES = tuple(Move)
DATA = ROOT / "results/E-0016/data"
ORIG = ROOT / "results/RL-2steps/evaluation/conservative-original-p2/dev"
MODEL = ROOT / "results/verification-rl80/wave3-conservative/model.pt"


def rows(bank):
    assert bank in ("dev","train")
    return [json.loads(line) for line in (DATA / (bank+".jsonl")).read_bytes().splitlines()]


def environment(row):
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    return Environment(level, health_period=2)


def complete(view):
    kinds = set()
    for y, row in enumerate(view.memory):
        for x, c in enumerate(row):
            if c in "FR" and all("?" not in line[x-1:x+2] for line in view.memory[y-1:y+2]):
                kinds.add(c)
    return len(kinds) == 2


if __name__ == "__main__":
    output = []
    for row in rows("dev"):
        rec = json.loads((ORIG / (row["name"]+".json")).read_bytes())
        env = environment(row)
        first = None
        one = None
        for action in rec["actions"]:
            if first is None and complete(env.view):
                first = env.steps
            if one is None and env.refuels + env.repairs:
                one = env.steps
            env.step(MOVES[int(action)])
        assert env.status.name == rec["outcome"]
        output.append(dict(name=row["name"], first=first, one=one, outcome=env.status.name,
                           actions=rec["actions"], refuels=env.refuels, repairs=env.repairs))
    (HERE/"baseline_dev.json").write_text(json.dumps(output), encoding="utf8")
    for kind in ("one","first"):
        print(kind,Counter((a[kind] is not None,a["outcome"]) for a in output))
