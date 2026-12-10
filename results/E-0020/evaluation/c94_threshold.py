"""Пороговый интерфейс E-0094 к зарегистрированному оценщику E-0020."""
from contextlib import redirect_stdout
from pathlib import Path
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate


def threshold(candidate, registration_hash, validation_hash):
    directory = evaluate.HERE / "runs" / candidate
    registration = evaluate.HERE / "frozen" / candidate / "registered.json"
    frozen = registration.read_bytes()
    if evaluate.sha(frozen) != registration_hash or json.loads(frozen)["spec"]["validation_sha256"] != validation_hash:
        raise ValueError("Frozen registration mismatch")
    summary = evaluate.read_json(directory / "complete.json")
    tape = (directory / "outcomes.jsonl").read_bytes()
    rows = [json.loads(line) for line in tape.splitlines()]
    if (summary["run"] != candidate or summary["candidate"] != candidate
            or summary["registered_sha256"] != registration_hash or summary["validation_sha256"] != validation_hash
            or summary["outcomes_sha256"] != evaluate.sha(tape) or summary["maps"] != 100
            or len(rows) != 100 or len({r["name"] for r in rows}) != 100):
        raise ValueError("Official evaluation binding mismatch")
    for r in rows:
        if (r["steps"] != len(r["commands"]) or r["status"] not in {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"}
                or r["success"] != int(r["status"] == "SUCCESS")):
            raise ValueError("Invalid official outcome")
    score = sum(r["success"] for r in rows)
    if score != summary["score"]:
        raise ValueError("Official summary mismatch")
    return score >= 86


def public_decision(candidate, registration, validation):
    directory = evaluate.HERE / "runs" / candidate
    if not (directory / "complete.json").exists():
        if directory.exists():
            raise RuntimeError("Incomplete official evaluation")
        # The registered evaluator also prints its private summary on success.
        with open(os.devnull, "w") as private, redirect_stdout(private):
            evaluate.run(candidate, candidate, registration)
    return threshold(candidate, registration, validation)


if __name__ == "__main__":
    print(json.dumps(public_decision(evaluate.identifier(sys.argv[1]), evaluate.hexdigest(sys.argv[2]),
                                     evaluate.hexdigest(sys.argv[3]))))
