"""Independently replay a frozen PP05 or FR05 handoff on the pinned E18-dev."""
import argparse
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("C:/Users/David/University/Diplom")
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def inspect_handoff(exp, phase):
    if phase == "PP05":
        source = exp / "runs/PP05-handoff.json"
        assert (source.parent / "PP03-complete.json").is_file()
        h = load_json(source)
        assert h["phase"] == phase and Path(h["input"]["path"]).resolve() == DEV.resolve()
        entries = [h[key] for key in ("module", "weights", "input", "reference", "score")] + h["dependencies"]
        pins = {Path(entry["path"]): entry["sha256"] for entry in entries}
        weights, ref = Path(h["weights"]["path"]), Path(h["reference"]["path"])
    else:
        source = exp / "evaluation/intake.json"
        h = load_json(source)
        assert h["arm"] == "E-0050" and h["run"] == phase
        pins = {ROOT / "results" / key: digest for key, digest in h["inputs"].items()}
        weights, ref = (ROOT / "results" / h[key] for key in ("weights", "reference"))
    assert weights in pins and ref in pins and exp / "policy_impl.py" in pins
    expected_roots = [exp, ROOT / "results/E-0018", ROOT / "maze"]
    for path, digest in pins.items():
        assert any(path.resolve().is_relative_to(base.resolve()) for base in expected_roots)
        assert sha(path) == digest, path
    return source, weights, ref, pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("PP05", "FR05"))
    parser.add_argument("--out", type=Path, help="directory for a new independent replay")
    args = parser.parse_args()
    phase = args.phase
    exp = ROOT / "results" / ("E-0051" if phase == "PP05" else "E-0050")
    handoff, weights, ref, pins = inspect_handoff(exp, phase)
    assert sha(DEV) == DEV_HASH
    maps = read_lines(DEV)
    ref_rows = read_lines(ref)
    reference = {r["name"]: r for r in ref_rows}
    assert len(reference) == len(maps) == len(ref_rows) == 100
    assert reference.keys() == {r["name"] for r in maps}
    sys.path[:0] = [str(exp), str(ROOT / "results/E-0018"), str(ROOT)]
    import torch
    from maze.environment import Environment, Status
    from maze.levels import Level
    from policy import MOVES, BlindView
    from policy_impl import load_policy

    torch.manual_seed(0)
    torch.set_num_threads(1)
    out = args.out or exp / "evaluation" / phase
    out.mkdir(parents=True, exist_ok=True)
    physics = [ROOT / "maze" / (name + ".py") for name in ("grid", "interface", "environment", "memory", "levels")]
    save(out / "manifest.json", dict(phase=phase, handoff=sha(handoff), weights=sha(weights), reference=sha(ref),
         dev=DEV_HASH, verifier=sha(Path(__file__)), inputs={str(p.relative_to(ROOT)): v for p,v in pins.items()},
         physics={p.name:sha(p) for p in physics}, torch=torch.__version__))
    mismatches = []
    reasons = Counter()
    families = Counter()
    with (out / "dev.jsonl").open("x", encoding="utf-8") as stream, torch.inference_mode():
        for row in maps:
            env = Environment(Level.parse("\n".join([row["name"], f"{row['fuel']} {row['health']}", *row["grid"]])))
            actor = load_policy(weights)
            moves = []
            while env.status is Status.RUNNING:
                action = actor(BlindView.observe(env.view))
                moves.append(str(MOVES.index(action)))
                env.step(action)
            actual = dict(name=row["name"], family=row["family"], status=env.status.name,
                          success=int(env.status is Status.SUCCESS), steps=env.steps, moves="".join(moves),
                          refuels=env.refuels, repairs=env.repairs)
            different = [k for k in actual if actual[k] != reference[row["name"]][k]]
            if different:
                mismatches.append(dict(name=row["name"], fields=different))
            reasons[actual["status"]] += 1
            families[actual["family"]] += actual["success"]
            stream.write(json.dumps(actual) + "\n")
            stream.flush()
    save(out / "verification.json", dict(phase=phase, n=len(maps), score=reasons["SUCCESS"], families=families,
         reasons=reasons, mismatches=mismatches, raw=sha(out / "dev.jsonl")))
    print(phase, reasons["SUCCESS"], len(mismatches), flush=True)
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
