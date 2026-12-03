"""Independent command for one registered full replay on the fixed development bank."""
import argparse
import re
import time

from experiment import DATA, HASHES, RUNS, append, digest, json, load_bank, result_counts, save
from policy_impl import BlindView, MOVES, load_policy
from maze.environment import Environment, Status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registered-id", required=True, type=str)
    parser.add_argument("--reference", required=True, choices=["R01D", "R02D4", "R02D8"])
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}", args.registered_id):
        parser.error("Use a new registered run identifier")
    bank = load_bank("dev")
    reference = RUNS / args.reference
    meta = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    stage, step = meta["source"]
    weights = RUNS / stage / f"step-{step}.pt"
    if digest(weights) != meta["source_sha256"]:
        raise ValueError("Reference weights changed")
    expected = {r["name"]: r for line in (reference / "episodes.jsonl").read_text().splitlines()
                if (r := json.loads(line))}
    if set(expected) != set(bank):
        raise ValueError("Development bank and reference records differ")
    out = RUNS / args.registered_id
    out.mkdir(exist_ok=False)
    save(out / "manifest.json", dict(id=args.registered_id, reference=args.reference,
                                    dev_sha256=digest(DATA / "dev.jsonl"), declared=HASHES["dev"],
                                    weights_sha256=digest(weights)))
    begin = time.monotonic()
    outcomes = []
    for name, (family, level) in bank.items():
        env, actor, cmds = Environment(level), load_policy(weights), []
        while env.status is Status.RUNNING:
            action = actor(BlindView.observe(env.view))
            cmds.append(str(MOVES.index(action)))
            env.step(action)
        row = dict(name=name, family=family, status=env.status.name,
                   success=int(env.status is Status.SUCCESS), steps=env.steps, moves="".join(cmds))
        row["match"] = all(row[k] == expected[name][k] for k in ("status", "steps", "moves"))
        append(out / "episodes.jsonl", row)
        outcomes.append(row)
    summary = dict(**result_counts(outcomes), matches=sum(r["match"] for r in outcomes),
                   seconds=time.monotonic() - begin)
    save(out / "summary.json", summary)
    print(summary)
    if summary["matches"] != len(bank):
        raise RuntimeError("Reference trajectories differ")


if __name__ == "__main__":
    main()
