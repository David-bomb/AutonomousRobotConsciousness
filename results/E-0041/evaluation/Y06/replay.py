"""Y06. Recompute the Y05 selection and drive the public actor on E18-dev."""
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1]
ROOT = EXP.parents[1]
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
sys.path[:0] = [str(EXP), str(ROOT / "results/E-0018"), str(ROOT)]
import torch
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, MOVES
from policy_impl import load_policy


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)


def main():
    torch.set_num_threads(1)
    assert digest(DEV) == DEV_HASH
    data = rows(DEV)
    names = {r["name"] for r in data}
    assert len(names) == len(data) == 100
    y05 = EXP / "runs/Y05"
    inputs = json.loads((y05 / "inputs.json").read_bytes())
    assert inputs["dev"] == DEV_HASH
    assert all(digest(EXP / name) == pin for name, pin in inputs["code"].items())
    summary = {r["tag"]: r for r in rows(y05 / "scores.jsonl")}
    assert set(summary) == {"rl-10", "rl-25", "rl-40"}
    comparison = {}
    for update in (10, 25, 40):
        tag = f"rl-{update}"
        records = rows(y05 / (tag + ".jsonl"))
        assert len(records) == 100 and {r["name"] for r in records} == names
        wins = [r for r in records if r["status"] == "SUCCESS"]
        score = len(wins)
        steps = sum(r["steps"] for r in wins)
        assert (score, steps) == (summary[tag]["score"], summary[tag]["steps"])
        comparison[tag] = dict(success=score, successful_steps=steps, update=update,
                               weights=digest(EXP / "runs/Y04T" / (tag + ".pt")))
    tag = min(comparison, key=lambda t: (-comparison[t]["success"], comparison[t]["successful_steps"],
                                        comparison[t]["update"]))
    weights = y05 / "frozen.pt"
    assert digest(weights) == comparison[tag]["weights"]
    reference = y05 / (tag + ".jsonl")
    expected = {r["name"]: r for r in rows(reference)}
    files = [Path(__file__), ROOT / "results/E-0018/policy.py",
             *(ROOT / "maze" / (name + ".py") for name in ("environment", "interface", "levels", "memory", "grid"))]
    write(OUT / "manifest.json", dict(tag=tag, comparison=comparison, dev=DEV_HASH,
          actor=inputs["code"], weights=digest(weights), reference=digest(reference),
          driver_and_environment={p.relative_to(ROOT).as_posix():digest(p) for p in files}))
    wrong = []
    successes = 0
    fam = {}
    with (OUT / "dev.jsonl").open("x", encoding="utf-8") as file:
        for r in data:
            env = Environment(Level.parse("\n".join([r["name"], f"{r['fuel']} {r['health']}", *r["grid"]])))
            actor = load_policy(weights)
            moves = []
            while env.status is Status.RUNNING:
                action = actor(BlindView.observe(env.view))
                moves.append(str(MOVES.index(action)))
                env.step(action)
            got = dict(name=r["name"], family=r["family"], status=env.status.name,
                       success=int(env.status is Status.SUCCESS), steps=env.steps, moves="".join(moves),
                       refuels=env.refuels, repairs=env.repairs)
            differences = [k for k in ("family","status","success","steps","moves") if got[k] != expected[r["name"]][k]]
            if differences:
                wrong.append(dict(name=r["name"], fields=differences))
            successes += got["success"]
            fam[r["family"]] = fam.get(r["family"],0) + got["success"]
            file.write(json.dumps(got) + "\n")
            file.flush()
    write(OUT / "verification.json", dict(tag=tag, n=len(data), successes=successes, families=fam,
          mismatches=wrong, rows_sha=digest(OUT / "dev.jsonl")))
    print(tag, successes, "mismatches", len(wrong))
    return int(bool(wrong))


if __name__ == "__main__":
    raise SystemExit(main())
