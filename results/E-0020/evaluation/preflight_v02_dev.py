"""После назначения проверить замороженный worker на первой карте E-0018 dev."""
import argparse
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
DEV = RESULTS / "E-0018/data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
REFERENCES = {
    "G05": "E-0021/evaluation/G06/outcomes.jsonl",
    "E21-L05": "E-0021/evaluation/L06/outcomes.jsonl",
    "H12": "E-0021/evaluation/H14b/outcomes.jsonl",
    "Q02": "E-0022/evaluation/Q03/outcomes.jsonl",
    "L02": "E-0024/evaluation/L04/outcomes.jsonl",
    "M03": "E-0025/evaluation/M04/outcomes.jsonl",
    "MX03": "E-0026/runs/MX06-dev-replay/episodes.jsonl",
}


def main(args):
    sys.path.insert(0, str(HERE))
    import evaluate as ev

    ev.check(sys.flags.isolated and sys.dont_write_bytecode, "Нужны -I -B")
    candidate, run = ev.identifier(args.candidate), ev.identifier(args.run)
    registration, reference_sha = ev.hexdigest(args.registration_sha), ev.hexdigest(args.reference_sha)
    frozen = HERE / "frozen" / candidate
    directory = HERE / "audit-dev" / run
    directory.mkdir()
    ev.write_new(directory / "started.json", dict(run=run, dev_sha256=DEV_SHA, utc=ev.now(),
                 candidate=candidate, source=args.source, registration_sha256=registration,
                 reference_sha256=reference_sha))
    try:
        raw = ev.checked_child(frozen, "registered.json").read_bytes()
        ev.check(ev.sha(raw) == registration, "SHA регистрации")
        record = json.loads(raw)
        ev.check(record["candidate"] == candidate and record["versions"] == ev.versions()
                 and record["inference"] == ev.INFERENCE
                 and record["evaluator_sha256"] == ev.sha((HERE / "evaluate.py").read_bytes()),
                 "Заморозка или оценщик изменились")
        spec = record["spec"]
        ev.check(ev.reviewed_dependencies(spec, spec["files"]) == record.get("extra_imports", {}),
                 "Изменились внешние зависимости")
        snapshot = directory / "snapshot"
        ev.copy_checked_snapshot(frozen, snapshot, record)
        dev = DEV.read_bytes()
        ref = (RESULTS / REFERENCES[args.source]).read_bytes()
        ev.check(ev.sha(dev) == DEV_SHA and ev.sha(ref) == reference_sha, "SHA dev или эталонной трассы")
        first = json.loads(dev.split(b"\n", 1)[0])
        expected = json.loads(ref.split(b"\n", 1)[0])
        ev.check(first["name"] == expected["name"] == "e18-dev-terraces-006", "Первая карта dev")
        sys.path.insert(0, str(snapshot / "runtime"))
        row = ev.play(first, 1, directory, snapshot, spec, {})
        ev.write_new(directory / "outcome.json", row)
        from maze.interface import Move
        moves = [tuple(Move)[int(i)].name for i in expected["moves"]]
        ev.check(row["commands"] == moves and all(row[k] == expected[k] for k in ("name", "status", "steps")),
                 "Изолированный worker отличается от независимого dev-повтора")
        ev.write_new(directory / "complete.json", dict(run=run, exact=True, steps=len(moves), utc=ev.now(),
                     status=row["status"], maps=1, registration_sha256=registration, dev_sha256=DEV_SHA))
    except BaseException as exc:
        ev.write_new(directory / "failed.json", dict(utc=ev.now(), error=repr(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("run")
    parser.add_argument("registration_sha")
    parser.add_argument("source", choices=REFERENCES)
    parser.add_argument("reference_sha")
    main(parser.parse_args())
