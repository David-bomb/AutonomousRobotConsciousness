"""E86's closed data entry points and logging. The actor never imports this module."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys


HERE = Path(__file__).resolve().parent
ROOT = Path(r"C:\Users\David\University\Diplom")
RESULTS = ROOT / "results"
RUNS = HERE / "runs"
TRAIN = RESULTS / "E-0020/train-t01/train.jsonl"
DEV = RESULTS / "E-0018/data/dev.jsonl"
INDEX = RESULTS / "E-0047/runs/J01/index.jsonl"
PINS = {TRAIN: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        INDEX: "13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c"}
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.extend([str(ROOT), str(RESULTS / "E-0018")])
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, MOVES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_bank(path):
    data = path.read_bytes()
    if path not in PINS or hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError(f"unapproved input: {path}")
    return [json.loads(line) for line in data.splitlines()]


def collection():
    train, index = read_bank(TRAIN), read_bank(INDEX)
    if len(train) != len(index) or any(row["name"] != ix["name"] or row["family"] != ix["family"]
                                         for row, ix in zip(train, index)):
        raise ValueError("T01 index mismatch")
    families = sorted({row["family"] for row in train})
    split = {}
    for role, count in (("tune", 2), ("held", 8), ("fit", 100)):
        groups = []
        for family in families:
            items = (i for i, row in enumerate(index) if row["role"] == role and row["family"] == family)
            group = sorted(items, key=lambda i: hashlib.sha256(("86001/"+index[i]["name"]).encode()).digest())
            if len(group) < count:
                raise ValueError("insufficient T01 role")
            groups.append(group[:count])
        split[role] = [i for stripe in zip(*groups) for i in stripe]
    return train, index, split


def env(row):
    return Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")


def output(tag):
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=False)
    dependencies = [ROOT / "maze" / (f+".py") for f in ("interface", "environment", "grid", "levels", "memory")]
    dependencies += [RESULTS / "E-0018/policy.py", RESULTS / "E-0078/route_base.py"]
    save(out/"pins.json", {"stage": tag, "utc": datetime.now(timezone.utc).isoformat(),
                            "python": platform.python_version(),
                            "author_code": {p.name: sha(p) for p in sorted(HERE.glob("*86.py"))},
                            "dependencies": {str(p.relative_to(ROOT)): sha(p) for p in dependencies},
                            "permitted_input_pins": {str(p.relative_to(ROOT)): h for p, h in PINS.items()}})
    return out


def snapshots(row, ix):
    from world86 import public
    episode = env(row)
    prefix = []
    history = [public(BlindView.observe(episode.view))]
    yield history[-1], prefix.copy(), history.copy()
    for action in ix["moves"][:min(5, max(0, len(ix["moves"])-1))]:
        episode.step(MOVES[int(action)])
        if episode.status is not Status.RUNNING:
            raise ValueError("early terminal in registered snapshot prefix")
        prefix.append(int(action))
        history.append(public(BlindView.observe(episode.view)))
    if prefix:
        yield history[-1], prefix, history


def replay_history(row, board, prefix, original):
    from world86 import public
    # The evaluator gets start/resources first; this function is unreachable from the actor.
    y, x = next((y, line.index("A")) for y, line in enumerate(row["grid"]) if "A" in line)
    if board[y][x] != ".":
        return {"same": False, "first_difference": 0, "field": "start"}
    grid = list(board)
    grid[y] = grid[y][:x] + "A" + grid[y][x+1:]
    episode = env(dict(row, grid=grid))
    for t, expected in enumerate(original):
        actual = public(BlindView.observe(episode.view))
        for key in expected:
            if actual[key] != expected[key]:
                return {"same": False, "first_difference": t, "field": key}
        if episode.status is not Status.RUNNING:
            return {"same": False, "first_difference": t, "field": "status"}
        if t < len(prefix):
            episode.step(MOVES[prefix[t]])
    return {"same": True}
