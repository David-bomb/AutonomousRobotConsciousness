"""V-W06-1. Independent E18-dev driver. Use only after recording the freeze."""
import argparse
from collections import Counter
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = HERE.parent
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
SELECTION = STUDY / "runs/W05/selection.json"
WEIGHTS = STUDY / "runs/W05/frozen.pt"
OUT = HERE / "V-W06-1"
PUBLIC_FIELDS = {"memory", "window", "position", "dx", "dy", "fuel_distance", "repair_distance", "last_move", "moved"}
CODE_PATHS = [STUDY / n for n in ("separators.py", "policy_impl.py", "guard_base.py", "direction_base.py", "route_base.py")]
CODE_PATHS += [ROOT / "results/E-0018/policy.py"]
CODE_PATHS += [ROOT / "maze" / (n + ".py") for n in ("environment", "interface", "levels", "grid", "memory")]
sys.path[:0] = [str(STUDY), str(ROOT / "results/E-0018"), str(ROOT)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def record(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def manifest():
    selection = json.loads(SELECTION.read_bytes())
    u = selection["u"]
    if u not in (8, 16, 32):
        raise ValueError(f"Unknown selected snapshot {u}")
    scores = rows(SELECTION.parent / "scores.jsonl")
    if [r["tag"] for r in scores] != [f"rl-{n:02}" for n in (8, 16, 32)]:
        raise ValueError("Incomplete checkpoint selection")
    best = min(scores, key=lambda r: (-r["success"], r["success_steps"], int(r["tag"][3:])))
    tag = f"rl-{u:02}"
    if best["tag"] != tag or digest(WEIGHTS) != selection["sha"] or digest(DEV) != DEV_HASH:
        raise ValueError("Freeze disagrees with selection or registered dev data")
    author_code = json.loads((SELECTION.parent / "inputs.json").read_bytes())["code"]
    for path in CODE_PATHS:
        if path.parent == STUDY and digest(path) != author_code[path.name]:
            raise ValueError(f"W05 actor changed: {path.name}")
    tapes = SELECTION.parent / (tag + ".jsonl")
    return dict(dev=DEV_HASH, weights=digest(WEIGHTS), selection=digest(SELECTION), tag=tag, tapes=digest(tapes),
                code={p.relative_to(ROOT).as_posix(): digest(p) for p in CODE_PATHS + [Path(__file__)]},
                infer="CPU, eval, inference_mode, argmax, 1 thread, fresh Policy and Environment per map")


def run():
    frozen = json.loads((OUT / "freeze.json").read_bytes())
    if frozen != manifest():
        raise ValueError("The frozen manifest has changed")
    import torch
    import scipy
    import numpy as np
    from maze.environment import Environment, Status
    from maze.interface import Move
    from maze.levels import Level
    from policy import BlindView
    from policy_impl import Model, Policy, distances
    from separators import completions

    panel = rows(DEV)
    if len(panel) != 100 or len({r["name"] for r in panel}) != 100 or {f.name for f in fields(BlindView)} != PUBLIC_FIELDS:
        raise ValueError("Wrong dev set or policy interface")
    actions = {move: str(i) for i, move in enumerate(Move)}
    torch.set_num_threads(1)
    model = Model().eval().requires_grad_(False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    running = OUT / "episodes.jsonl"
    with torch.inference_mode(), running.open("x", encoding="utf-8") as f:
        for r in panel:
            title = r["name"]
            level = Level.parse("\n".join([title, f'{r["fuel"]} {r["health"]}', *r["grid"]]))
            env = Environment(level)
            actor = Policy(model)
            distances.cache_clear()
            completions.cache_clear()
            moves = []
            while env.status is Status.RUNNING:
                action = actor(BlindView.observe(env.view))
                moves.append(actions[action])
                env.step(action)
            data = dict(name=title, family=r["family"], status=env.status.name,
                        success=int(env.status is Status.SUCCESS), steps=env.steps, moves="".join(moves),
                        refuels=env.refuels, repairs=env.repairs)
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            f.flush()
    observed = rows(running)
    reference = rows(SELECTION.parent / (frozen["tag"] + ".jsonl"))
    by_name = {r["name"]: r for r in reference}
    by_family = Counter()
    differences = []
    for r in observed:
        by_family[r["family"]] += r["success"]
        ref = by_name.get(r["name"], {})
        for k, v in r.items():
            if v != ref.get(k):
                differences.append(dict(name=r["name"], field=k, actual=v, author=ref.get(k)))
    identical_panel = len(reference) == len(by_name) == 100 and set(by_name) == {r["name"] for r in observed}
    unchanged = frozen == manifest()
    success = identical_panel and not differences and unchanged
    report = dict(matches=success, complete_panel=identical_panel, unchanged_manifest=unchanged,
                  finishes=sum(by_family.values()), by_family=by_family,
                  statuses=Counter(r["status"] for r in observed), physical_commands=sum(r["steps"] for r in observed),
                  tapes_sha256=digest(running), torch=torch.__version__, scipy=scipy.__version__,
                  numpy=np.__version__, python=sys.version, disagreements=differences)
    record(OUT / "verification.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}))
    return not success


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        frozen = manifest()
        OUT.mkdir(exist_ok=True)
        record(OUT / "freeze.json", frozen)
        print(json.dumps(frozen))
    else:
        sys.exit(run())
