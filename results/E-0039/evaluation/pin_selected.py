"""Recompute the registered dev selection from primary logs before independent replay."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from repeat_selected import ROOT, RESULTS, PHYSICS, BRANCH, digest


DEV = RESULTS / "E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
G05 = RESULTS / "E-0021/conditional/runs/G05-u12-dev.jsonl"


def read(path):
    return json.loads(path.read_bytes())


def read_episodes(path, names):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == 100 and {r["name"] for r in rows} == names
    for r in rows:
        assert len(r["moves"]) == r["steps"] and r["success"] == (r["status"] == "SUCCESS")
    return rows


def planner(branch, names):
    pick = read(branch / "selection.json")
    assert digest(G05) == "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    original = {r["name"] for r in read_episodes(G05, names) if r["success"]}
    budget = read(branch / "budget.json")["N"]
    table = []
    successful_steps = {}
    lock = read(branch / "actor-lock.json")
    for phase, update in zip(("P04a","P04b","P04c"), (budget//4,budget//2,budget), strict=True):
        run = branch / "runs" / phase
        meta = read(run / "manifest.json")
        sums = read(run / "summary.json")
        reference = run / "episodes.jsonl"
        weights = branch / "runs/P03" / f"u-{update:04}/actor.pt"
        assert branch / meta["source"] == weights and digest(weights) == meta["weights"]
        assert meta["lock"] == lock and meta["dev"] == DEV_HASH and meta["hard"] is False
        rows = read_episodes(reference, names)
        success = sum(r["success"] for r in rows)
        common = sum(r["steps"] for r in rows if r["success"] and r["name"] in original)
        assert (success, common, digest(reference)) == (sums["success"], sums["common_success_steps"], sums["episodes_sha256"])
        successful_steps[phase] = {r["name"]: r["steps"] for r in rows if r["success"]}
        table.append(dict(phase=phase, update=update, success=success,
                          weights_hash=digest(weights), reference_hash=digest(reference)))
    shared = original.intersection(*successful_steps.values())
    for row in table:
        row["common_maps"] = len(shared)
        row["common_steps"] = sum(successful_steps[row["phase"]][name] for name in shared)
    win = min(table,key=lambda r:(-r["success"],r["common_steps"],r["update"]))
    assert pick["phase"] == win["phase"] and pick["sha256"] == win["weights_hash"] and pick["score"] == win["success"]
    assert Path(pick["weights"]) == Path("runs/P03") / f"u-{win['update']:04}/actor.pt"
    pinned = {}
    for relative, expected in lock.items():
        path = ROOT / relative
        assert digest(path) == expected
        if path.is_relative_to(RESULTS):
            pinned[path] = expected
    return win, table, branch / pick["weights"], branch / "runs" / win["phase"] / "episodes.jsonl", pinned, branch / "selection.json"


def paths(branch, names):
    run = branch / "runs"
    assert (run / "PH04-complete.json").is_file()
    handoff_path = run / "PH06-handoff.json"
    handoff = read(handoff_path)
    pick = read(run / "PH-RL-selected.json")
    assert handoff["selected"] == pick and handoff["phase"] == "PH06"
    table = []
    for update in (2,8,16,32):
        phase = ("PH03" if update == 2 else "PH04") + f"-u{update:02}"
        reference = run / (phase+"-dev.jsonl")
        rows = read_episodes(reference, names)
        n = sum(r["success"] for r in rows)
        assert n == read(run / (phase+"-score.json"))["success"]
        table.append(dict(phase=phase,update=update,success=n,reference_hash=digest(reference),
                          weights_hash=digest(run / (phase+".pt"))))
    win = min(table,key=lambda r:(-r["success"],r["update"]))
    weights = run / "frozen.pt"
    reference = run / (win["phase"]+"-dev.jsonl")
    assert (pick["tag"],pick["update"],pick["score"],pick["sha256"]) == (win["phase"],win["update"],win["success"],win["weights_hash"])
    declared = {Path(v["path"]):v["sha256"] for v in [handoff[k] for k in ("input","module","weights","reference","score")]+handoff["dependencies"]}
    local = [branch/n for n in ("guard_base.py","direction_base.py","route_base.py","policy_impl.py","path_kernel.cpp","path_kernel.dll")]
    physics = [ROOT / "maze" / (f+".py") for f in PHYSICS]
    verified = [*local, *physics, RESULTS/"E-0018/policy.py", DEV, weights, reference, run/(pick["tag"]+"-score.json")]
    assert set(verified) == set(declared) and all(digest(p) == declared[p] for p in verified)
    start = read(run / "PH04-started.json")["code"]
    assert all(start[p.name] == declared[p] for p in local)
    pinned = {p:declared[p] for p in [*local, RESULTS/"E-0018/policy.py"]}
    return win, table, weights, reference, pinned, handoff_path


def main(name):
    branch = RESULTS / BRANCH[name]
    assert digest(DEV) == DEV_HASH
    names = {json.loads(line)["name"] for line in DEV.read_bytes().splitlines()}
    assert len(names) == 100
    win, table, weights, reference, pinned, registration = (planner if name=="P06" else paths)(branch,names)
    pinned.update({weights:win["weights_hash"], reference:win["reference_hash"]})
    assert all(digest(p)==v for p,v in pinned.items())
    report = dict(run=name, winner=win, candidates=table, selected_weights_sha256=digest(weights),
                  reference_sha256=digest(reference),registration_sha256=digest(registration),
                  weights=weights.relative_to(branch).as_posix(),reference=reference.relative_to(branch).as_posix(),
                  sha256={p.relative_to(RESULTS).as_posix():v for p,v in pinned.items()},
                  runner_sha256=digest(Path(__file__).with_name("repeat_selected.py")), selection_check_sha256=digest(Path(__file__)))
    output = branch / "evaluation" / (name+"-pins.json")
    with output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(name, win, sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1])
