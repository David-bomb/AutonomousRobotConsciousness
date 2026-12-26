"""Независимые зарегистрированные повторы только E-0018 dev; CPU/1."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / "results/E-0018"
DEV = OLD / "data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
TRAIN_HASH = "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65"
BRANCH = {"I04a": "itinerary", "I04b": "itinerary", "S04": "spatial", "R03": "resource"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


def write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)
        file.write("\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(run):
    branch = EXP / BRANCH[run]
    runs = branch / "runs"
    if run.startswith("I"):
        source = "I00" if run == "I04a" else "I02"
        meta, = rows(runs / source / "metadata.jsonl")
        code = {branch / "policy_impl.py": meta["hashes"]["policy_impl.py"],
                branch / "train.py": meta["hashes"]["train.py"], OLD / "policy.py": meta["hashes"]["policy.py"]}
        weight, reference = (("initial.pt","initial.jsonl") if source == "I00" else ("frozen.pt","rl-08.jsonl"))
        expected = {"I04a":"3eb4ad114c23541e582b11b4c4f38796fdf3d63285f1de0fed394a7a160a2bb2",
                    "I04b":"2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"}[run]
        code[runs / source / weight] = expected
        require(meta["banks"] == {"dev": DEV_HASH, "train": TRAIN_HASH}, "I bank")
        return branch, runs/source/weight, runs/source/reference, code
    if run == "R03":
        selection = read(branch / "paired-results.json")
        source = selection["selected"]
        require(source in {"R01D", "R02D4", "R02D8"}, "R selection")
        meta = read(runs / source / "manifest.json")
        require(meta["dataset"] == DEV_HASH and meta["split"] == "dev", "R bank")
        parent, step = meta["source"]
        require((parent, step) in {("R01P", 2), ("R02T", 4), ("R02T", 8)}, "R weights")
        weight = runs / parent / f"step-{step}.pt"
        code = {ROOT / k: v for k,v in meta["code"].items()}
        require(selection["sha256"] == meta["source_sha256"], "R hash")
        code[weight] = selection["sha256"]
        return branch, weight, runs/source/"episodes.jsonl", code
    selection = read(runs / "E20-S02/summary.json")
    step = selection["selected"]
    require(step in (4,8), "S selection")
    meta = read(runs / "E20-S02/input.json")
    require(meta["banks"]["dev"] == DEV_HASH, "S bank")
    weight = runs / "E20-S01" / f"u{step}.pt"
    code = {ROOT / k:v for k,v in meta["code"].items()}
    code[weight] = selection["results"][str(step)]["weights"]
    return branch, weight, runs / "E20-S02" / f"u{step}.jsonl", code


def replay(run, dest):
    import torch

    branch, weights, historical, pins = inputs(run)
    approved_sources = {branch / name for name in ("policy_impl.py","train.py","experiment.py","pilot.py",
                                                  "protocol.md","spatial.cpp","spatial.dll")}
    environment = [ROOT / "maze" / (f+".py") for f in ("__init__","environment","interface","grid","levels","memory")]
    require(set(pins) <= approved_sources | {weights, OLD/"policy.py", *environment}, "Unexpected source pin")
    for path, expected in pins.items():
        require(digest(path.read_bytes()) == expected.lower(), f"Hash mismatch {path.name}")
    raw = DEV.read_bytes()
    require(digest(raw) == DEV_HASH, "dev SHA")
    cases = [json.loads(line) for line in raw.splitlines()]
    originals = rows(historical)
    require(len(cases) == len(originals) == len({r["name"] for r in cases}) == 100, "dev count")
    require([r["name"] for r in originals] == [r["name"] for r in cases], "dev order")
    require(sorted(Counter(r["family"] for r in cases).values()) == [10]*10, "dev families")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    sys.path[:0] = [str(OLD), str(ROOT), str(branch)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy import BlindView
    from policy_impl import load_policy
    actions = tuple(Move)
    paths = sorted(set(pins) | set(environment) | {OLD/"policy.py", weights, historical, Path(__file__)})
    manifest = {"run":run, "policy":str(branch/"policy_impl.py"), "weights":str(weights),
                "reference":str(historical), "device":"cpu", "threads":torch.get_num_threads(),
                "torch":str(torch.__version__), "python":sys.version,
                "move_order":[m.name for m in actions], "dev_sha256":DEV_HASH, "maps":100,
                "sha256":{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in paths}}
    if run == "I04b":
        other = branch/"runs/I02/rl-08.pt"
        a,b = [torch.load(p,map_location="cpu",weights_only=True) for p in (weights,other)]
        require(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a), "Different I02 weights")
        manifest["selected_tensor_equality"] = list(a.keys())
        manifest["rl08_archive_sha256"] = digest(other.read_bytes())
    write(dest/"inputs.json",manifest)
    differences = []
    counts = Counter({r["family"]:0 for r in cases})
    steps = 0
    with (dest/"outcomes.jsonl").open("x",encoding="utf-8") as file, torch.inference_mode():
        for case, ref in zip(cases, originals, strict=True):
            lv = Level.parse("\n".join([case["name"], f'{case["fuel"]} {case["health"]}', *case["grid"]]))
            env = Environment(lv)
            decide = load_policy(weights)
            moves = []
            while env.status is Status.RUNNING:
                action = decide(BlindView.observe(env.view))
                require(type(action) is Move, "Unexpected action")
                moves.append(str(actions.index(action)))
                env.step(action)
            row = {"name":case["name"],"family":case["family"],"status":env.status.name,
                   "success":int(env.status is Status.SUCCESS),"steps":env.steps,
                   "refuels":env.refuels,"repairs":env.repairs,"moves":"".join(moves)}
            file.write(json.dumps(row)+"\n")
            file.flush()
            counts[row["family"]] += row["success"]
            steps += env.steps
            diff = [k for k in row if row[k]!=ref[k]]
            if diff:
                differences.append({"name":row["name"],"fields":diff})
    for path in paths:
        require(digest(path.read_bytes()) == manifest["sha256"][str(path.relative_to(ROOT))], "Input changed during replay")
    result = {"run":run,"maps":100,"score":sum(counts.values()),"steps":steps,"by_family":counts,
              "matches":100-len(differences),"differences":differences,
              "outcomes_sha256":digest((dest/"outcomes.jsonl").read_bytes())}
    write(dest/"result.json",result)
    print(json.dumps(result),flush=True)
    require(not differences,"Replay differs from reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=BRANCH)
    run = parser.parse_args().run
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    dest = OUT / run
    dest.mkdir(exist_ok=False)
    write(dest/"started.json",{"run":run,"start":time.time()})
    try:
        replay(run,dest)
    except BaseException as error:
        write(dest/"failed.json",{"error":repr(error),"end":time.time()})
        raise
