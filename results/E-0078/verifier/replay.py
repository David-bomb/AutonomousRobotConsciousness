"""AM05, independent driver. Only the preregistered E18 dev panel and selected SUM."""
from collections import Counter
from dataclasses import fields
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
OUT = HERE / "AM05"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
SUM = EXP / "runs/AM04-SUM"
ACTOR = ("mass_policy.py", "service_expert.py", "guard_base.py", "direction_base.py", "route_base.py")
PHYSICS = ("environment.py", "levels.py", "interface.py", "memory.py", "grid.py")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def write(p, data):
    with p.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def bind():
    assert digest(DEV) == DEV_HASH
    panel = rows(DEV)
    names = {r["name"] for r in panel}
    assert len(panel) == len(names) == 100
    assert sorted(Counter(r["family"] for r in panel).values()) == [10] * 10
    ranks = []
    for u in (8, 16, 32):
        tapes = rows(SUM / f"rl-{u:02}.jsonl")
        assert len(tapes) == 100 and {r["name"] for r in tapes} == names
        wins = [r for r in tapes if r["status"] == "SUCCESS"]
        ranks.append((-len(wins), sum(r["steps"] for r in wins), u))
    neg, length, u = min(ranks)
    weights = SUM / "frozen.pt"
    archive = SUM / f"rl-{u:02}.jsonl"
    selected = read(SUM / "selection.json")
    assert (u, -neg, digest(weights)) == (selected["update"], selected["score"], selected["sha"])
    assert digest(weights) == digest(EXP / f"runs/AM03t-SUM/rl-{u:02}.pt")
    trusted = read(SUM / "inputs.json")["code"]
    assert all(digest(EXP / name) == trusted[name] for name in ACTOR)
    files = [EXP / name for name in ACTOR] + [ROOT / "maze" / name for name in PHYSICS]
    files += [ROOT / "results/E-0018/policy.py", weights, archive, DEV]
    return dict(update=u, score=-neg, successful_steps=length, hashes={str(p.relative_to(ROOT)): digest(p) for p in files},
                ranks=ranks, reference=archive.name, weights=weights.name, independent_driver_sha256=digest(Path(__file__)))


def replay():
    frozen = read(OUT / "freeze.json")
    assert frozen == json.loads(json.dumps(bind()))
    sys.path[:0] = [str(EXP), str(ROOT / "results/E-0018"), str(ROOT)]
    import numpy as np
    import scipy
    import torch
    from mass_policy import load_policy
    from policy import BlindView
    from maze.interface import Move
    from maze.environment import Environment, Status
    from maze.levels import Level

    assert {f.name for f in fields(BlindView)} == {"memory", "window", "position", "dx", "dy", "fuel_distance",
                                                   "repair_distance", "last_move", "moved"}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    write(OUT / "started.json", dict(utc=datetime.now(timezone.utc).isoformat(), threads=1,
          device="cpu", inference="argmax", torch=torch.__version__, python=platform.python_version(),
          numpy=np.__version__, scipy=scipy.__version__))
    ref = {r["name"]: r for r in rows(SUM / frozen["reference"])}
    totals, fam, stops, diff = Counter(), Counter(), Counter(), []
    move_code = {move: str(i) for i, move in enumerate(Move)}
    with (OUT / "episodes.jsonl").open("x", encoding="utf-8") as episodes, (OUT / "calls.jsonl").open("x", encoding="utf-8") as calls, torch.inference_mode():
        for r in rows(DEV):
            name = r["name"]
            calls.write(json.dumps(dict(name=name, utc=datetime.now(timezone.utc).isoformat())) + "\n")
            calls.flush()
            scene = Environment(Level.parse("\n".join([name, f'{r["fuel"]} {r["health"]}', *r["grid"]])))
            actor = load_policy(SUM / frozen["weights"])
            moves = []
            while scene.status is Status.RUNNING:
                move = actor(BlindView.observe(scene.view))
                moves.append(move_code[move])
                scene.step(move)
            win = int(scene.status is Status.SUCCESS)
            row = dict(name=name, family=r["family"], steps=scene.steps, moves="".join(moves),
                       status=scene.status.name, success=win, refuels=scene.refuels, repairs=scene.repairs)
            episodes.write(json.dumps(row) + "\n")
            episodes.flush()
            differences = [k for k in row if row[k] != ref[name].get(k)]
            if differences:
                diff.append({"name": name, "fields": differences})
            totals.update(maps=1, wins=win, commands=scene.steps, refuels=scene.refuels, repairs=scene.repairs)
            fam[r["family"]] += win
            stops[scene.status.name] += 1
    unchanged = frozen == json.loads(json.dumps(bind()))
    write(OUT / "verdict.json", dict(totals=totals, families=fam, stops=stops, differences=diff,
                                      unchanged=unchanged, episodes_sha256=digest(OUT / "episodes.jsonl")))
    assert unchanged and not diff and totals["maps"] == 100


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        result = bind()
        OUT.mkdir(exist_ok=False)
        write(OUT / "freeze.json", result)
    elif sys.argv[1:] == ["run"]:
        replay()
    else:
        raise SystemExit("use freeze or run")
