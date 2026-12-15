"""Verify hashes and compare the seven fixed E-0018 dev measurements, without rollouts."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def outcome(rows):
    return dict(success=sum(r["success"] for r in rows), n=len(rows),
                successful_steps=sum(r["steps"] for r in rows if r["success"]),
                reasons=dict(Counter(r["status"] for r in rows)),
                families={f: sum(r["success"] for r in rows if r["family"] == f)
                          for f in sorted({r["family"] for r in rows})})


def paired(before, after):
    a = {r["name"]: r for r in before}
    b = {r["name"]: r for r in after}
    if len(a) != 100 or set(a) != set(b):
        raise ValueError("Incomplete pairing")
    acquired = sorted(n for n, r in a.items() if not r["success"] and b[n]["success"])
    lost = sorted(n for n, r in a.items() if r["success"] and not b[n]["success"])
    def example(name):
        x, y = a[name], b[name]
        first = next((i + 1 for i,(l,r) in enumerate(zip(x["moves"], y["moves"])) if l != r), None)
        return dict(name=name, family=x["family"], old_status=x["status"], new_status=y["status"],
                    old_steps=x["steps"], new_steps=y["steps"], first_changed_command=first)
    return dict(acquired=acquired, lost=lost, net=len(acquired)-len(lost),
                exact_traces=sum(r["moves"] == b[n]["moves"] for n, r in a.items()),
                first_acquired=example(acquired[0]) if acquired else None,
                first_lost=example(lost[0]) if lost else None)


def main():
    selected, checksums, rows = {}, {}, {"J00": lines(RUNS / "J00/dev.jsonl")}
    changes = {}
    for phase in ("J01s", "J02"):
        folder = RUNS / phase
        meta, result = read(folder / "manifest.json"), read(folder / "summary.json")
        for name, expected in result["artifacts"].items():
            if sha(folder / name) != expected:
                raise ValueError(f"{phase}/{name} hash mismatch")
        if result["base_after_sha256"] != meta["base_state_sha256"]:
            raise ValueError("Base changed")
        scores = lines(folder / "scores.jsonl")
        winner = max(scores, key=lambda x: (x["success"], -x["success_steps"], -x["epoch"]))
        if result["selected"] != winner or sha(folder / "frozen.pt") != winner["weights_sha256"]:
            raise ValueError("Checkpoint selection mismatch")
        selected[phase] = winner
        checksums[phase] = dict(weights_sha256=winner["weights_sha256"], base=meta["base_state_sha256"],
                                peak_reserved_bytes=result["reserved"], seconds=result["seconds"])
        baseline = rows["J00"] if phase == "J01s" else rows["J01s/" + selected["J01s"]["tag"]]
        for score in scores:
            tag = phase + "/" + score["tag"]
            rows[tag] = lines(folder / (score["tag"] + ".jsonl"))
            summary = outcome(rows[tag])
            if summary["success"] != score["success"] or summary["successful_steps"] != score["success_steps"]:
                raise ValueError(f"Outcome mismatch {tag}")
            changes[tag] = paired(baseline, rows[tag])
    best_rl = rows["J02/" + selected["J02"]["tag"]]
    changes["selected_RL_vs_J00"] = paired(rows["J00"], best_rl)
    train = lines(RUNS / "J02/episodes.jsonl")
    assert len(train) == 160
    for row in train:
        assert len(row["moves"]) == row["steps"] and set(row["moves"]) <= set("01234567")
        assert row["reward"] == row["success"] - .002 * min(100, row["steps"])
    updates = lines(RUNS / "J02/updates.jsonl")
    assert len(updates) == 16 and updates[0]["changed_distributions"] > 0
    ready = read(RUNS / "J01t/ready.json")
    teacher_rows = [r for f in sorted((RUNS / "J01t").glob("shard-*.json")) for r in read(f)]
    if len(teacher_rows) != 1000 or len({r["name"] for r in teacher_rows}) != 1000:
        raise ValueError("Incomplete teacher trip records")
    teacher = dict(n=len(teacher_rows), samples=ready["n"], statuses=dict(Counter(r["status"] for r in teacher_rows)),
                   families=dict(Counter(r["family"] for r in teacher_rows if r["status"] == "SUCCESS")))
    inventory = {phase: {str(p.relative_to(RUNS/phase)): sha(p) for p in (RUNS/phase).glob("*") if p.is_file()}
                 for phase in ("J00","J01s","J02")}
    dst = HERE / "fit-results.json"
    dst.write_text(json.dumps(dict(outcomes={tag: outcome(v) for tag,v in rows.items()}, paired=changes,
             selected=selected, verification=checksums, train=outcome(train), teacher_rollouts=teacher, first_update=updates[0],
             inventory=inventory), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for tag in rows:
        pair = changes.get(tag, {})
        print(tag, outcome(rows[tag])["success"], len(pair.get("acquired", [])), len(pair.get("lost", [])))


def replay_dev(run_id):
    from concurrent.futures import ProcessPoolExecutor
    import re
    from fit import DEV, bank, dev_episode, log, save, setup_eval

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}", run_id):
        raise ValueError("Use a new registered ASCII run ID")
    selected = read(RUNS / "J02/selected.json")
    path = RUNS / "J02/frozen.pt"
    if sha(path) != selected["weights_sha256"]:
        raise ValueError("J02 weights checksum mismatch")
    expected = {r["name"]: r for r in lines(RUNS / "J02" / (selected["tag"]+".jsonl"))}
    cases = bank(DEV)
    if len(cases) != 100 or set(expected) != {r["name"] for r in cases}:
        raise ValueError("Incomplete dev controls")
    out = RUNS / run_id
    out.mkdir(exist_ok=False)
    save(out / "inputs.json", dict(run=run_id, dev=DEV[1], weights=sha(path)))
    rows = []
    with ProcessPoolExecutor(2, initializer=setup_eval) as pool:
        for r in pool.map(dev_episode, [(case, path) for case in cases]):
            r["match"] = all(r[k] == expected[r["name"]][k] for k in ("status", "steps", "moves"))
            log(out, "dev.jsonl", r)
            rows.append(r)
    count = sum(r["match"] for r in rows)
    save(out / "summary.json", dict(**outcome(rows), exact=count))
    if count != len(cases):
        raise ValueError("Saved reference differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dev-id", help="New, separately registered verifier run ID")
    args = parser.parse_args()
    if args.replay_dev_id:
        replay_dev(args.replay_dev_id)
    else:
        main()
