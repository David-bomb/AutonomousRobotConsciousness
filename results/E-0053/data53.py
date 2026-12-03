"""Fixed training/dev paths, per-map seeds and complete episodes in the original environment."""
import json
import hashlib
import re
from functools import lru_cache
from pathlib import Path
import time

from physical_policy import (
    BlindView, E47, HERE, ROOT, MOVES, Policy, make_actor, make_guard, sha, torch, np,
)
from maze.environment import Environment, Status
from maze.levels import Level
from maze.grid import wave

TRAIN = ROOT / "results/E-0020/train-t01/train.jsonl"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
SPLIT = E47 / "runs/J01/split.json"
ARCHIVE = ROOT / "results/E-0021/conditional/runs/G05-u12-dev.jsonl"
ARCHIVE_HASH = "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
PINS = {TRAIN: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        SPLIT: "3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def record(path, obj):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(obj, ensure_ascii=False), file=f)


def lines(path):
    with path.open(encoding="utf-8-sig") as src:
        return [json.loads(line) for line in src]


def bank(split):
    path = {"fit": TRAIN, "dev": DEV}[split]
    if sha(path) != PINS[path]:
        raise ValueError("Bank hash changed")
    if split == "dev":
        rows = lines(path)
        assert len(rows) == len({row["name"] for row in rows}) == 100
        return rows
    if sha(SPLIT) != PINS[SPLIT]:
        raise ValueError("Split hash changed")
    names = {name for name, kind in read(SPLIT).items() if kind == "fit"}
    if len(names) != 7200:
        raise ValueError("Wrong number of fit names")
    rows = []
    with path.open("rb") as f:
        for raw in f:
            match = re.search(rb'"name"\s*:\s*"([^"]+)"', raw)
            if not match:
                raise ValueError("Missing T01 row name")
            if match[1].decode("ascii") in names:
                rows.append(json.loads(raw))
    if set(r["name"] for r in rows) != names or len(rows) != len(names):
        raise ValueError("Duplicate or missing fit geometry")
    return rows


def schedule(rows, seed, n):
    families = sorted({row["family"] for row in rows})
    groups = [[row for row in rows if row["family"] == f] for f in families]
    if len(groups) != 10 or any(len(g) != 720 for g in groups):
        raise ValueError("Unexpected family split")
    rng = np.random.default_rng(seed)
    return [groups[i % 10][int(rng.integers(720))] for i in range(n)]


@lru_cache(maxsize=1)
def current_guard():
    return make_guard()


@lru_cache(maxsize=1)
def current_actor(snapshot):
    return make_actor(weights=snapshot).eval()


def episode(job):
    row, snapshot, serial, seed = job
    policy = Policy(current_actor(snapshot), current_guard())
    env = Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))
    rng = np.random.default_rng([seed, serial]) if seed is not None else None
    commands = []
    deviations = []
    shares = []
    probability_hash = hashlib.sha256()
    items, logp = [], []
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        data, prob, share = policy.evaluate(view)
        probability_hash.update(prob.astype("<f4", copy=False).tobytes())
        if rng is None:
            action = int(prob.argmax())
        else:
            p = prob.astype(np.float64)
            p /= p.sum()
            action = min(7, int(np.searchsorted(p.cumsum(), rng.random(), side="right")))
            items.append(data)
            logp.append(np.log(p[action]))
        commands.append(str(action))
        deviations.append(str(int(action != data[-1])))
        shares.append(share)
        env.step(MOVES[action])
    result = dict(name=row["name"], family=row["family"], status=env.status.name,
                  success=int(env.status is Status.SUCCESS), steps=env.steps,
                  refuels=env.refuels, repairs=env.repairs, moves="".join(commands),
                  deviated="".join(deviations), mean_gate=float(np.mean(shares)), serial=serial,
                  probability_sha256=probability_hash.hexdigest())
    if rng is None:
        return result, None
    distances = {p: d for p, d, _ in wave(env.level.grid, [env.level.goal])}
    start, end = distances[env.level.start], distances[env.position]
    result.update(d_start=start, d_end=end, reward=result["success"] + .10 *
                  float(np.clip((start - end) / max(1, start), -1, 1)) - .001 * min(env.steps, 150))
    return result, ([np.stack(group) for group in zip(*items)], np.asarray(logp, np.float32))


def worker():
    torch.set_num_threads(1)
