"""Verify the frozen E52 handoff and replay the preregistered snapshot on E18 dev."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

EV = Path(__file__).resolve().parent
BRANCH = EV.parent
RESULTS = BRANCH.parent
ROOT = RESULTS.parent
ENGINE = RESULTS / "E-0022/evaluation/repeat.py"
ENGINE_SHA = "817b72fed5bc1e6415cec4aaa28828556f9bb8069d29e7becbb1024b4cf6b862"
DEV = "results/E-0018/data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
FILES = ("results/E-0052/policy_impl.py", "results/E-0018/policy.py",
         "results/E-0047/runs/J03/frozen.pt", "results/E-0047/policy_impl.py",
         "results/E-0047/guard_base.py", "results/E-0047/direction_base.py",
         "results/E-0047/route_base.py", *(f"maze/{p}.py" for p in
         ("environment", "memory", "levels", "grid", "interface")))
FIELDS = ("name", "family", "success", "moves", "status", "steps", "refuels", "repairs")
CASES = {"D06": ("D05", "rl", "D04T/frozen.pt", "handoff-manifest.json"),
         "DXL-R": ("DXL-E", "student", "DXL-T/student-frozen.pt", "handoff-long.json")}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def run(run_id):
    tag, label, snap, manifest_name = CASES[run_id]
    original = BRANCH / manifest_name
    handoff = read(original)
    if run_id == "DXL-R":
        prior = read(BRANCH / "runs/D05/rl-dev-summary.json")["score"]
        control = read(BRANCH / "runs/DXL-E/witness-dev-summary.json")["score"]
        assert handoff["score"] > max(prior, control)
    expected_ref = f"runs/{tag}/{label}-dev.jsonl"
    expected_weight = f"runs/{snap}"
    assert (handoff["run"], handoff["weights"], handoff["dev_reference"]) == (tag, expected_weight, expected_ref)
    weights, reference = (BRANCH / s for s in (expected_weight, expected_ref))
    expected = set(FILES) | {DEV, "results/E-0052/replay_dev.py", weights.relative_to(ROOT).as_posix(),
                             reference.relative_to(ROOT).as_posix()}
    locked = handoff["code_and_data"]
    assert set(locked) == expected and locked[DEV] == DEV_SHA and sha(ENGINE) == ENGINE_SHA
    first = read(BRANCH / "runs/D00/hashes.json")
    assert all(locked[k] == first[k] for k in FILES)
    assert all(sha(ROOT/k) == h for k,h in locked.items())
    assert read(BRANCH / "runs" / tag / "timing.json")["complete"]
    rows = [json.loads(row) for row in reference.read_bytes().splitlines()]
    assert len(rows) == len({r["name"] for r in rows}) == 100
    assert all(set(FIELDS) <= r.keys() and r["steps"] == len(r["moves"]) for r in rows)
    assert sum(r["success"] for r in rows) == handoff["score"]
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path.insert(0,str(ENGINE.parent))
    import repeat
    repeat.BRANCH[run_id] = BRANCH.name
    pins = dict(run=run_id, weights=expected_weight, reference=expected_ref, sha256={
        str((ROOT/k).relative_to(RESULTS).as_posix()): h for k,h in locked.items()
        if k.startswith("results/") and k != DEV}, handoff_sha256=sha(original), runner_sha256=sha(Path(__file__)))
    repeat.save(EV / (run_id+"-pins.json"), pins)
    out = EV / run_id
    out.mkdir(exist_ok=False)
    repeat.save(out / "started.json", dict(run=run_id, utc_epoch=time.time(), manifest=manifest_name))
    # Training/teacher modules and geometry banks are outside this run's dependency set.
    # Restrict project results opened by the evaluator. Permit import-cache paths only for pinned modules.
    from importlib.util import source_from_cache
    allowed = {os.path.normcase(os.path.abspath(ROOT/k)) for k in expected}
    allowed.update(os.path.normcase(os.path.abspath(p)) for p in
                   (ENGINE, EV/(run_id+"-pins.json"), Path(__file__)))
    prefix = os.path.normcase(os.path.abspath(RESULTS)) + os.sep
    output = os.path.normcase(os.path.abspath(out)) + os.sep
    reads = set()
    def boundary(event, args):
        if event not in ("open","ctypes.dlopen") or not args or not isinstance(args[0], (bytes,str)):
            return
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not path.startswith(prefix) or path.startswith(output):
            return
        if path.endswith(".pyc"):
            path = os.path.normcase(source_from_cache(path))
        if path not in allowed:
            raise RuntimeError(f"Undeclared result dependency: {path}")
        reads.add(path)
    sys.addaudithook(boundary)
    try:
        repeat.replay(run_id, out)
        got = [json.loads(row) for row in (out/"outcomes.jsonl").read_bytes().splitlines()]
        by_name = {r["name"]: r for r in rows}
        assert len(got) == len({r["name"] for r in got}) == 100
        matches = {k:sum(r[k] == by_name[r["name"]][k] for r in got) for k in FIELDS}
        result = read(out/"result.json")
        audit = dict(matches=matches, commands=sum(r["steps"] for r in got),
                     repairs=sum(r["repairs"] for r in got), refuels=sum(r["refuels"] for r in got),
                     score=result["score"], by_family=result["by_family"], outcome_sha256=sha(out/"outcomes.jsonl"),
                     result_sha256=sha(out/"result.json"), weights_sha256=sha(weights),
                     opened_results=sorted(reads), handoff_sha256=pins["handoff_sha256"])
        repeat.save(out/"audit.json", audit)
        assert all(v==100 for v in matches.values()) and result["matches"]==100
        with (out/"verdict.md").open("x", encoding="utf-8") as f:
            f.write(f"# E-0052 · независимый {run_id}\n\n"
                    f"Воспроизведён {tag}, {result['score']}/100 на E18-dev. Все 100 полных трасс совпали. "
                    f"Сверены {audit['commands']} команд, длины, терминалы, {audit['refuels']} заправок "
                    f"и {audit['repairs']} ремонтов. Новая штатная среда и актор на каждую карту, "
                    "CPU, один поток, наблюдение BlindView. Все обращения к исследовательским файлам "
                    "разрешались по явному списку и записаны в аудит.\n\n"
                    f"Снимок `{expected_weight}`, SHA-256 `{audit['weights_sha256']}`. "
                    f"SHA-256 манифеста `{pins['handoff_sha256']}`, исходов `{audit['outcome_sha256']}`, "
                    f"результата `{audit['result_sha256']}`. [Аудит](audit.json) · [Команды](outcomes.jsonl)\n")
    except BaseException as exc:
        repeat.save(out/"failed.json", dict(error=repr(exc)))
        raise


if __name__ == "__main__":
    run(sys.argv[1])
