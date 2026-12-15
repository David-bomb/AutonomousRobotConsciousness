"""Первый ход, после которого B физически недостижима, в каждой неудачной поездке diverse v2."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

from run_junction_spare import AGENT, BANK_SHA, DATA, MOVES, Environment, diverse_levels, replay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E-0017"))
from failures import inspect
from maze.grid import wave


def diagnose(job):
    row, level = job
    # inspect использует split, имя и уровень из кортежа исторического стенда.
    case = ("diverse", row["name"], None, None, level)
    record = inspect((case, dict(actions=row["actions"], status=row["outcome"]), AGENT))
    assert record["initial"], row["name"]
    env = Environment(level)
    for digit in row["actions"][:record["step"] - 1]:
        env.step(MOVES[int(digit)])
    goal_distances = {p: d for p, d, _ in wave(level.grid, [level.goal])}
    record["before_goal"] = goal_distances[env.position]
    record["before_health"] = env.health
    env.step(MOVES[int(row["actions"][record["step"] - 1])])
    record["after"] = dict(position=env.position, fuel=env.fuel, health=env.health,
                           dF=env.view.fuel_distance, dR=env.view.repair_distance,
                           dB=goal_distances[env.position], moved=env.moved)
    # Независимый признак нехватки ресурса: и B, и ближайшая подходящая
    # станция лежат дальше, чем запас позволяет проехать после выбранного хода.
    health_moves = 2 * env.health - env.steps % 2
    goal = goal_distances[env.position]
    record["out_of_reach"] = [
        kind for kind, stock, distance in (("F", env.fuel, env.view.fuel_distance),
                                           ("R", health_moves, env.view.repair_distance))
        if goal > stock and (distance is None or distance > stock)
    ]
    record["final_step"] = row["final"]["steps"]
    return record


if __name__ == "__main__":
    bank = (DATA / "diverse-100.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(bank).hexdigest() == BANK_SHA
    levels = diverse_levels()
    rows = replay(levels, [json.loads(line) for line in (HERE / "junction-spare.jsonl").read_bytes().splitlines()])
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(diagnose, [(r, levels[r["name"]]) for r in rows if r["outcome"] != "SUCCESS"]))
    print(json.dumps(records, indent=2, ensure_ascii=False))
