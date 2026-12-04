"""Нативная среда, неизменные банки train/dev и измерения каждой поездки."""
import copy
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIPLOM = HERE.parents[1]
sys.path.insert(0, str(DIPLOM))
sys.path.insert(0, str(DIPLOM / "results/E-0018"))
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level
from policy import BlindView

MOVES = tuple(Move)
SIZES = (10, 50, 100, 200, 500, 700, 1000)
PATHS = {"train": DIPLOM / "results/E-0093/data/train.jsonl",
         "dev": DIPLOM / "results/E-0018/data/dev.jsonl"}
REWARDS = {"base": (.01, 3., .125), "half": (.005, 3., .125),
           "late": (.01, 4., .125), "curve": (.01, 3., .25)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_rows(split):
    return [json.loads(line) for line in PATHS[split].read_bytes().splitlines()]


def subsets(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row["name"])
    rng = random.Random(9400)
    for family in sorted(by_family):
        rng.shuffle(by_family[family])
    return {str(n): [by_family[f][i] for i in range(n // 10) for f in sorted(by_family)]
            for n in SIZES}


def penalty(t, scale, version):
    alpha, boundary, curve = REWARDS[version]
    x = t / scale
    if x <= 1:
        shape = math.sqrt(x)
    else:
        shape = 1 + .5 * (x - 1) + curve * max(0., x - boundary) ** 2
    return min(.15, alpha * shape)


@lru_cache(maxsize=1100)
def template(name, grid, fuel, health):
    level = Level.parse("\n".join([name, f"{fuel} {health}", *grid]))
    return Environment(level)


class Ride:
    def __init__(self, row, version):
        self.row = row
        self.version = version
        env = template(row["name"], tuple(row["grid"]), row["fuel"], row["health"])
        self.env = copy.copy(env)
        self.env.reset()
        self.h, self.w = len(row["grid"]), len(row["grid"][0])
        self.seen = np.zeros((self.h,self.w), dtype=bool)
        self.covered = self.last_discovery = self.bumps = 0
        self.trace = bytearray()
        self.total = self.cost = 0.
        self.observe_area()

    def view(self):
        return BlindView.observe(self.env.view)

    def observe_area(self):
        x, y = self.env.position
        block = self.seen[max(0,y-1):y+2, max(0,x-1):x+2]
        new = block.size - int(block.sum())
        if new:
            block[:] = True
            self.covered += new
            self.last_discovery = self.env.steps

    def step(self, action):
        self.env.step(MOVES[action])
        self.trace.append(48 + action)
        self.bumps += int(not self.env.moved)
        self.observe_area()
        cost = penalty(self.env.steps, self.w + self.h, self.version)
        reward = float(self.env.status == Status.SUCCESS) - (cost - self.cost)
        self.cost = cost
        self.total += reward
        return reward, self.env.status != Status.RUNNING

    def record(self):
        env = self.env
        success = int(env.status == Status.SUCCESS)
        assert abs(self.total - (success - self.cost)) < 1e-8
        return dict(name=self.row["name"], family=self.row["family"], status=env.status.name,
                    w=self.w, h=self.h, steps=env.steps, length=env.steps/(self.w+self.h),
                    success=success, bonus=success, penalty=self.cost, actual_return=self.total,
                    coverage=self.covered/self.seen.size, bumps=self.bumps, refuels=env.refuels,
                    repairs=env.repairs, stale=env.steps-self.last_discovery, reward=self.version,
                    commands=self.trace.decode())


def summary(records):
    if not records:
        return {"episodes": 0}
    steps = sum(r["steps"] for r in records)
    basic = dict(episodes=len(records), maps=len({r["name"] for r in records}),
                 successes=sum(r["success"] for r in records), steps=steps,
                 coverage=np.mean([r["coverage"] for r in records]),
                 bump_rate=sum(r["bumps"] for r in records)/max(1,steps),
                 early_losses=sum(not r["success"] and r["length"] <= 1 for r in records),
                 stale_losses=sum(not r["success"] and r["stale"] >= r["w"]+r["h"]
                                  and r["penalty"] < .15 for r in records))
    for success in (0,1):
        group = [r for r in records if r["success"] == success]
        stats = {"n": len(group)}
        if group:
            for field in ("steps","length","coverage","penalty","actual_return"):
                stats[field] = np.percentile([r[field] for r in group], [50,90]).tolist()
            stats["reached_first"] = sum(r["length"] >= 1 for r in group)/len(group)
            stats["reached_second"] = sum(r["length"] >= REWARDS[r["reward"]][1] for r in group)/len(group)
            stats["reached_cap"] = sum(r["penalty"] >= .15 for r in group)/len(group)
        basic["success" if success else "failure"] = stats
    return basic


def baseline():
    out = HERE / "runs/C94-BASE"
    out.mkdir(parents=True, exist_ok=False)
    train = load_rows("train")
    splits = subsets(train)
    assert all(len(set(splits[str(n)])) == n for n in SIZES)
    assert all(set(splits[str(a)]) <= set(splits[str(b)]) for a,b in zip(SIZES,SIZES[1:]))
    write_json(out/"subsets.json", {"seed":9400,"bank":digest(PATHS["train"]), "splits":splits})
    rng = random.Random(9401)
    records = []
    with (out/"episodes.jsonl").open("x", encoding="utf-8") as file:
        for row in load_rows("dev"):
            ride = Ride(row, "base")
            while ride.env.status == Status.RUNNING:
                ride.step(rng.randrange(8))
            records.append(ride.record())
            file.write(json.dumps(records[-1]) + "\n")
    result = summary(records)
    write_json(out/"result.json",dict(result, seed=9401, dev_hash=digest(PATHS["dev"]),
                                     split_hash=digest(out/"subsets.json"),code=digest(Path(__file__))))
    print(result, flush=True)


if __name__ == "__main__":
    baseline()

