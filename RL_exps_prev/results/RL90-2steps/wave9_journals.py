"""Bind W9 selection journals to the exact registered policy, map bank and ordered episode."""
from functools import lru_cache
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from prepare_wave3 import DIP, HERE, ROOT, digest

W4_SEAL = "51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3"
DEV_SHA = "4ce3fcd9106332497bf6a6e6ad26040aae303fc297a77dc7606828c5edabe8a6"
ARCHIVE_SHA = "37687d41fdfdb9acdc3d64aab7d028a529c8a211c7f9064b0df75a29e781694a"
SCOPE_FIELDS = ("candidate", "policy_sha256", "bank", "bank_sha256")
FAMILIES = ("first", "combined")
LABELS = ("dev", "1", "2", "3", "4")


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@contextmanager
def append_locked(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Both platforms release the OS lock when the descriptor closes, including on failure.
        yield stream


def bank(label):
    check(label in LABELS, f"Unknown W9 bank {label!r}")
    if label == "dev":
        source = ROOT / "results/E-0016/data/dev.jsonl"
        expected = DEV_SHA
    else:
        folder = HERE / "development-seven"
        source = folder / f"block-{label}.jsonl"
        expected = json.loads((folder / "manifest.json").read_bytes())["banks"][source.name]["sha256"]
    raw = source.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, f"Bank fingerprint mismatch: {source}")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == len({r["geometry"] for r in rows}) == len({r["name"] for r in rows}) == 100, source)
    return rows, expected


def scope(family, label, bank_sha):
    check(family in (*FAMILIES, "wave4"), f"Unknown W9 selection policy {family!r}")
    check(label in LABELS and not (family == "wave4" and label == "dev"), f"Invalid bank {family}/{label}")
    if family == "wave4":
        registration = digest(DIP / "wave4" / "seal.json")
        check(registration == W4_SEAL, "Wrong W4 baseline seal")
    else:
        registration = digest(HERE / "wave9-candidates.json")
    policy = fingerprint({"registration": registration, "family": family, "health_period": 2})
    return dict(candidate=family, policy_sha256=policy, bank=label, bank_sha256=bank_sha)


def journal_path(family, label):
    if family == "wave4":
        return HERE / "fresh-seven-runs" / "wave4-0" / f"block-{label}.jsonl"
    return HERE / "first-central" / family / f"{label}.jsonl"


@lru_cache(maxsize=1)
def archive_by_hash(raw):
    check(hashlib.sha256(raw).hexdigest() == ARCHIVE_SHA, "Untrusted W9 journal replay receipt")
    return json.loads(raw)["journals"]


def archive():
    return archive_by_hash((HERE / "wave9-journal-replay.json").read_bytes())


def payload_hash(row):
    return fingerprint({k: v for k, v in row.items() if k not in SCOPE_FIELDS})


def identity(row, item, binding, registration):
    name = f"{binding['candidate']}/{binding['bank']}/{item['name']}"
    check((row["id"], row["geometry"]) == (item["name"], item["geometry"]), f"Wrong episode in {name}")
    if binding["candidate"] == "wave4":
        check(row["tier"] == item["tier"], f"Wrong tier in {name}")
    else:
        check(row.get("seal") == registration, f"Wrong registration in {name}")
    tagged = any(k in row for k in SCOPE_FIELDS)
    if tagged:
        check(all(row.get(k) == v for k, v in binding.items()), f"Wrong policy or bank in {name}")
    return tagged


@lru_cache(maxsize=3)
def scorer(family):
    sys.path.insert(0, str(ROOT))
    if family in FAMILIES:
        import first_combined
        expected = json.loads((HERE / "wave9-candidates.json").read_bytes())["code"]
        check(digest(Path(first_combined.__file__)) == expected, "Wrong W9 implementation at import")
        return first_combined.Solver(ROOT, family == "combined").scores
    check(family == "wave4", family)
    folder = DIP / "wave4"
    check(digest(folder / "seal.json") == W4_SEAL, "Wrong W4 baseline seal")
    spec = json.loads((folder / "seal.json").read_bytes())
    for n, h in spec["files"].items():
        check(digest((folder / n).resolve()) == h, n)
    sys.path[:0] = [str((folder / p).resolve()) for p in spec["pythonpath"]]
    from importlib import import_module
    entry = import_module(spec["entry"])
    return entry.load((folder / spec["weights"]).read_bytes()).policy.scores


def replay(row, item, family):
    """Consume only the saved tape. Stop at the first discrepancy, never complete a missing route."""
    choose = scorer(family)
    from maze.environment import Environment, Status
    from maze.interface import Move
    from maze.levels import Level
    moves = tuple(Move)
    actions = bytes.fromhex(row["actions"])
    name = f"{family}/{item['name']}"
    check(len(actions) == row["steps"], f"Wrong tape length in {name}")
    level = Level.parse("\n".join([item["name"], f"{item['fuel']} {item['health']}", *item["grid"]]))
    env = Environment(level, health_period=2)
    pair = (None, None)
    # On a saved loop the public state and the true previous readings completely determine the score.
    cache = {}
    for t, action in enumerate(actions):
        check(env.status is Status.RUNNING, f"Extra action in {name} at {t}")
        view = env.view
        key = view, pair
        prescribed = cache.get(key)
        if prescribed is None:
            prescribed = int(choose(view, pair).argmax())
            cache[key] = prescribed
        check(action == prescribed, f"Wrong registered action in {name} at {t}: {action} != {prescribed}")
        pair = view.fuel_distance, view.repair_distance
        env.step(moves[action])
    actual = (env.status.name, env.steps, env.refuels, env.repairs)
    expected = (row["outcome"], row["steps"], row["fuel_stops" if family == "wave4" else "refuels"], row["repairs"])
    check(env.status is not Status.RUNNING and actual == expected, f"Wrong terminal in {name}: {actual} != {expected}")


def validate(rows, maps, binding, *, complete):
    family, label = binding["candidate"], binding["bank"]
    check(len(rows) == len(maps) if complete else len(rows) <= len(maps), f"Incomplete or excess rows: {family}/{label}")
    certificate = archive().get(f"{family}/{label}")
    if certificate is not None and certificate["scope"] != binding:
        certificate = None
    registration = W4_SEAL if family == "wave4" else digest(HERE / "wave9-candidates.json")
    for i, (row, item) in enumerate(zip(rows, maps)):
        tagged = identity(row, item, binding, registration)
        if certificate is not None:
            check(payload_hash(row) == certificate["rows"][i], f"Unverified journal row at {family}/{label}/{i}")
        else:
            check(tagged, f"Unbound legacy row at {family}/{label}/{i}")
            replay(row, item, family)
