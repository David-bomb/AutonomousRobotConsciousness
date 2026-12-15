"""Учебный банк пустых полей и финишный штраф E-0096."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from maze.grid import wave
from maze.interface import Move
from maze.levels import Level

SIZES = (16, 32, 80)
TIERS = ((5, 10, 1, 1), (10, 18, 2, 3), (19, 35, 4, 8))
CAP = 0.15
SCALE = CAP / (math.log(2) + 1 + math.expm1(3) / 2)


def excess_penalty(commands, shortest):
    x = max(0, commands - shortest) / max(2, shortest / 2)
    if x <= 1:
        return SCALE * math.log1p(x)
    if x <= 3:
        return SCALE * (math.log(2) + (x - 1) / 2)
    if x >= 6:
        return CAP
    return SCALE * (math.log(2) + 1 + math.expm1(x - 3) / 2)


def create_map(tier, index, split, rng, width, height):
    _, _, low, high = TIERS[tier - 1]
    distance = rng.randint(low, high)
    group = index % 8
    dx, dy = tuple(Move)[group].value
    dx, dy = dx * distance, dy * distance
    # Each 16-map prefix contains straight and turning diagonal journeys.
    if dx and dy and distance > 1 and index // 8 % 2:
        shorter = rng.randint(1, distance - 1)
        if (group + index // 16) % 2:
            dx = shorter if dx > 0 else -shorter
        else:
            dy = shorter if dy > 0 else -shorter
    x = rng.randint(max(0, -dx), min(width-1, width-1-dx))
    y = rng.randint(max(0, -dy), min(height-1, height-1-dy))
    start, goal = (x, y), (x+dx, y+dy)
    cells = [(i,j) for j in range(height) for i in range(width) if (i,j) not in (start, goal)]
    stations = rng.sample(cells, 2)
    grid = [list("." * width) for _ in range(height)]
    for symbol, (i,j) in zip("ABFR", [start, goal, *stations]):
        grid[j][i] = symbol
    grid = ["".join(row) for row in grid]
    name = f"c96-{split}-p{tier}-{index+1:03}"
    level = Level.parse("\n".join([name, "100 100", *grid]))
    length = next(d for p,d,_ in wave(level.grid, [level.start]) if p == level.goal)
    assert length == distance
    return dict(name=name, family=f"open-{tier}", grid=grid, fuel=100, health=100,
                stage=1, tier=tier, group=group, shortest=length,
                geometry="x".join(map(str, sorted((width,height)))))


def build():
    # On a fully open rectangle, a sorted pair of sides is the entire road
    # geometry up to rotation and reflection. Exclude prior stage geometries.
    unavailable = set()
    for filename in ("train.jsonl", "stage.jsonl"):
        for line in (ROOT/"results/E-0095/data"/filename).read_bytes().splitlines():
            grid = json.loads(line)["grid"]
            if all("#" not in row for row in grid):
                unavailable.add(tuple(sorted((len(grid), len(grid[0])))))
    bank = {"train": [], "stage": []}
    for tier, (lo, hi, _, _) in enumerate(TIERS, 1):
        rng = random.Random(96000 + tier)
        shapes = [(w,h) for w in range(lo, hi+1) for h in range(w, hi+1)
                  if (w,h) not in unavailable]
        rng.shuffle(shapes)
        cut = max(2, len(shapes)//4)
        for split, pool, count in (("stage",shapes[:cut],16), ("train",shapes[cut:],80)):
            assert pool
            for index in range(count):
                w,h = rng.choice(pool)
                if rng.randrange(2):
                    w,h = h,w
                bank[split].append(create_map(tier,index,split,rng,w,h))
        unavailable.update(shapes)
    training = {row["geometry"] for row in bank["train"]}
    assert training.isdisjoint(row["geometry"] for row in bank["stage"])
    assert len({tuple(row["grid"]) for rows in bank.values() for row in rows}) == 288
    for split, rows in bank.items():
        path = HERE / f"{split}.jsonl"
        data = "".join(json.dumps(row,separators=(",",":"))+"\n" for row in rows).encode()
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"Different bank already exists at {path}")
        path.write_bytes(data)
    return {name: hashlib.sha256((HERE/f"{name}.jsonl").read_bytes()).hexdigest() for name in bank}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
