"""V88-REPLAY-1. Read the verifier's pinned inputs, then replay native E18-dev."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = ROOT / "results/E-0018/data/dev.jsonl"
BANK_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main():
    out = HERE / "V88-REPLAY-1"
    pin = json.loads((out / "pins.json").read_text(encoding="utf-8-sig"))
    inputs = pin["files"]
    assert str(DEV) in inputs and inputs[str(DEV)] == BANK_HASH
    assert all(sha(p) == h for p, h in inputs.items())
    assert pin["weights"] in inputs and pin["reference"] in inputs
    sys.path[:0] = [str(HERE.parent), str(ROOT), str(ROOT / "results/E-0018")]
    import torch
    from maze.environment import Environment, Status
    from maze.interface import Move
    from maze.levels import Level
    from policy import BlindView
    from actor88 import load_policy
    torch.set_num_threads(1)
    bank = read_lines(DEV)
    author_rows = read_lines(pin["reference"])
    if "selector" in pin:
        author_rows = [r for r in author_rows if all(r[k] == v for k, v in pin["selector"].items())]
    fields = pin["fields"]
    reference = {r[fields["name"]]: r for r in author_rows}
    assert len(reference) == len(author_rows) == len(bank) == 100
    assert {r["name"] for r in bank} == set(reference)
    indexed_moves = tuple(Move)
    differences = []
    totals = Counter()
    families = Counter()
    terminals = Counter()
    matched = Counter()
    with (out / "episodes.jsonl").open("x", encoding="utf-8") as raw, torch.inference_mode():
        for r in bank:
            actor = load_policy(Path(pin["weights"]))
            level = Level.parse("\n".join([r["name"], f"{r['fuel']} {r['health']}", *r["grid"]]))
            env = Environment(level)
            moves = []
            while env.status is Status.RUNNING:
                action = actor(BlindView.observe(env.view))
                moves.append(indexed_moves.index(action))
                env.step(action)
            actual = {"name": r["name"], "family": r["family"], "moves": moves,
                      "steps": env.steps, "status": env.status.name, "success": env.status is Status.SUCCESS,
                      "refuels": env.refuels, "repairs": env.repairs, "fuel": env.fuel, "health": env.health}
            other = reference[actual["name"]]
            row_diff = {}
            for key, source in fields.items():
                val = other[source]
                if key == "moves" and isinstance(val, str):
                    val = [int(c) for c in val]
                if key == "status" and val == env.status.value:
                    val = env.status.name
                if actual[key] != val:
                    row_diff[key] = {"expected": val, "observed": actual[key]}
                else:
                    matched[key] += 1
            if row_diff:
                differences.append({"name": r["name"], "differences": row_diff})
            raw.write(json.dumps(actual, ensure_ascii=False) + "\n")
            raw.flush()
            families[actual["family"]] += int(actual["success"])
            terminals[actual["status"]] += 1
            totals.update({k: int(actual[k]) for k in ("success", "steps", "refuels", "repairs")})
    checked_after = {p: sha(p) == h for p, h in inputs.items()}
    report = {"maps": len(bank), "exact": len(bank)-len(differences), "totals": totals, "families": families,
              "terminations": terminals, "matches_by_field": matched, "differences": differences,
              "pins_unchanged": checked_after, "episodes_sha256": sha(out / "episodes.jsonl")}
    with (out / "comparison.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print({"exact": report["exact"], **totals})
    if differences or not all(checked_after.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
