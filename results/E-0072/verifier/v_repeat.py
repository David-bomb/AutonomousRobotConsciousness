"""V72-A03-1. Read a frozen A only. Independently drive E18-dev through Policy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = HERE.parent
RUN = STUDY / "runs"
OUT = HERE / "V72-A03-1"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
SELECTION = RUN / "A02-A/selection.json"
WEIGHTS = RUN / "A02-A/frozen.pt"
sys.path[:0] = [str(STUDY), str(ROOT / "results/E-0018"), str(ROOT)]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines()]


def manifest():
    n = json.loads((RUN / "A01-budget/result.json").read_bytes())["updates"]
    eligible = [n//4, n//2, n]
    chosen = json.loads(SELECTION.read_bytes())
    scores = rows(SELECTION.parent / "scores.jsonl")
    assert [r["tag"] for r in scores] == [f"rl-{u:03}" for u in eligible]
    best = min(scores, key=lambda r: (-r["score"], r["success_steps"], int(r["tag"][3:])))
    assert best["tag"] == f'rl-{chosen["update"]:03}' and chosen["sha"] == sha(WEIGHTS)
    assert DEV_SHA == sha(DEV)
    files = [STUDY / n for n in ("policy_impl.py", "guard_base.py", "direction_base.py", "route_base.py",
                                  "hindsight.py", "itinerary_base.py", "service_expert.py")]
    author_code = json.loads((SELECTION.parent / "inputs.json").read_bytes())["code"]
    assert all(sha(p) == author_code[p.name] for p in files)
    files += [ROOT / "results/E-0018/policy.py", Path(__file__)]
    files += [ROOT / "maze" / (n+".py") for n in ("interface", "environment", "grid", "levels", "memory")]
    tape = SELECTION.parent / (best["tag"] + ".jsonl")
    return dict(arm="A", method="CPU argmax, 1 thread, public load_policy and fresh Environment per map", tag=best["tag"],
                dev=DEV_SHA, weights=chosen["sha"], selection=sha(SELECTION), author_tapes=sha(tape),
                code={p.relative_to(ROOT).as_posix(): sha(p) for p in files})


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def replay(freeze):
    import torch
    import numpy as np
    import scipy
    from dataclasses import fields
    from maze.environment import Environment, Status
    from maze.levels import Level
    from maze.interface import Move
    from policy_impl import load_policy, BlindView
    assert freeze == manifest()
    assert {f.name for f in fields(BlindView)} == {"position","dx","dy","memory","window","last_move","moved","fuel_distance","repair_distance"}
    panel = rows(DEV)
    assert len(panel) == len({r["name"] for r in panel}) == 100
    torch.set_num_threads(1)
    encoded = {a: str(i) for i, a in enumerate(Move)}
    dest = OUT / "episodes.jsonl"
    with torch.inference_mode(), dest.open("x", encoding="utf-8") as f:
        for r in panel:
            e = Environment(Level.parse("\n".join([r["name"], f'{r["fuel"]} {r["health"]}', *r["grid"]])))
            actor = load_policy(WEIGHTS)
            moves = []
            while e.status is Status.RUNNING:
                action = actor(BlindView.observe(e.view))
                moves.append(encoded[action])
                e.step(action)
            out = dict(name=r["name"],family=r["family"],status=e.status.name,success=int(e.status is Status.SUCCESS),
                       steps=e.steps,moves="".join(moves),refuels=e.refuels,repairs=e.repairs)
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            actor.features.cache_clear()
            actor.future.calculate.cache_clear()
    candidates = rows(dest)
    author = rows(SELECTION.parent / (freeze["tag"] + ".jsonl"))
    refs = {r["name"]: r for r in author}
    complete = len(author) == len(refs) == 100 and set(refs) == {r["name"] for r in candidates}
    diffs = [(r["name"], k, v, refs.get(r["name"], {}).get(k)) for r in candidates for k, v in r.items()
             if v != refs.get(r["name"], {}).get(k)]
    families = Counter()
    for r in candidates:
        families[r["family"]] += r["success"]
    report = dict(complete=complete, unchanged=freeze == manifest(), mismatches=diffs, finishes=sum(families.values()),
                  by_family=families, total_commands=sum(r["steps"] for r in candidates), stops=Counter(r["status"] for r in candidates),
                  episodes_sha=sha(dest), python=sys.version, torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__)
    write(OUT / "verification.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "mismatches"}))
    return not (report["unchanged"] and complete and not diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        frozen = manifest()
        OUT.mkdir(exist_ok=True)
        write(OUT / "freeze.json", frozen)
        print(json.dumps(frozen))
    else:
        sys.exit(replay(json.loads((OUT/"freeze.json").read_bytes())))
