"""После поездки найти первый ход, закрывший все физические пути к финишу."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from heapq import heappop, heappush
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E-0010/two-step"))
from adapted import Environment, MOVES, cases, two_step_controller
from bench import clear_episode_caches
from maze.frontier_automaton import _arrive
from maze.grid import cell, destination


class PhysicalFinish:
    """Точная внешняя оценка. Отдельные участки оканчиваются при первом обслуживании."""
    def __init__(self, level):
        self.grid = level.grid
        self.goal = level.goal
        self.edges = {}
        self.legs = {}

    def following(self, p):
        if p not in self.edges:
            neighbors = [destination(self.grid, p, m) for m in MOVES]
            self.edges[p] = [q for q in neighbors if q is not None]
            if None in neighbors:
                self.edges[p].append(p)
        return self.edges[p]

    def first_stops(self, p):
        if p in self.legs:
            return self.legs[p]
        queue = deque([(p, 0)])
        seen = {(p, 0)}
        stops = {}
        while queue:
            point, d = queue.popleft()
            length = d + 1
            for q in self.following(point):
                key = q, length % 2
                kind = cell(self.grid, *q)
                if q != point and kind in "FRB":
                    stops.setdefault(key, (q, kind, length))
                elif key not in seen:
                    seen.add(key)
                    queue.append((q, length))
        self.legs[p] = tuple(stops.values())
        return self.legs[p]

    def possible(self, p, fuel, health, left):
        queue = [(0, p, fuel, health)]
        seen = {}
        while queue:
            used, p, f, h = heappop(queue)
            if p == self.goal:
                return True
            if min(f, h) <= 0 or used >= left:
                continue
            stocks = seen.setdefault((p, h % 2), [])
            if any(of >= f and oh >= h for of, oh in stocks):
                continue
            stocks.append((f, h))
            for q, kind, distance in self.first_stops(p):
                after = _arrive(kind, distance, f, h, 2)
                if after and used + distance <= left:
                    heappush(queue, (used + distance, q, *after))
        return False


def inspect(job):
    case, row, name = job
    clear_episode_caches()
    env = Environment(case[4])
    judge = PhysicalFinish(case[4])
    track = []
    for digit in row["actions"]:
        v = env.view
        track.append((v.position, v.fuel, 2*v.health - env.steps%2, env.limit-env.steps))
        env.step(MOVES[int(digit)])
    assert env.status.name == row["status"]
    if not judge.possible(*track[0]):
        return dict(split=case[0], map=case[1], status=env.status.name, initial=False)
    lo, hi = 0, len(track)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if judge.possible(*track[mid]):
            lo = mid
        else:
            hi = mid
    env.reset()
    if name == "unseen-return":
        bot = two_step_controller(name)
    else:
        from trials import candidate
        bot = candidate(name)
    for digit in row["actions"][:lo]:
        move = bot.choose(env.view)
        assert move == MOVES[int(digit)]
        env.step(move)
    v = env.view
    move = bot.choose(v)
    assert move == MOVES[int(row["actions"][lo])]
    p, f, h, left = track[lo]
    good = []
    for option in MOVES:
        q = destination(env.level.grid, p, option)
        kind = cell(env.level.grid, *q) if q is not None else "."
        after = _arrive(kind, 1, f, h, 2)
        if after and judge.possible(q or p, *after, left-1):
            good.append(option.name)
    assert good and move.name not in good
    return dict(split=case[0], map=case[1], status=row["status"], initial=True, step=lo+1,
                position=p, fuel=f, health_moves=h, dF=v.fuel_distance, dR=v.repair_distance,
                goal_delta=[v.dx,v.dy], refuels=env.refuels, repairs=env.repairs,
                mode=bot.activity, move=move.name, viable=good, window=v.window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", nargs="?", default="unseen-return")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.agent == "unseen-return":
        with (HERE.parent / "E-0010/two-step/adapted-episodes.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["agent"] == args.agent]
    else:
        rows = [json.loads(s) for s in (HERE / f"{args.agent}.jsonl").read_bytes().splitlines()]
    maps = {case[:2]:case for case in cases()}
    assert len(rows) == len(maps) == 336
    jobs = [(maps[r["split"], r["map"]], r, args.agent) for r in rows if r["status"] != "SUCCESS"]
    with ProcessPoolExecutor(args.workers) as pool:
        failures = list(pool.map(inspect, jobs))
    (HERE / f"{args.agent}-failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1), encoding="utf8")
    print(Counter(r.get("mode", "невозможно со старта") for r in failures))


if __name__ == "__main__":
    main()
