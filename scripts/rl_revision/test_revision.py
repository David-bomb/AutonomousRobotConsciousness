"""Build the pinned sources, then run CPU-only checks in an isolated child."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


def run():
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise SystemExit("Use python -I -B -X utf8 test_revision.py")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import build

    tmp = build.local(build.ROOT / "tmp")
    files = build.prepare()
    pins = json.loads((here / "sources.json").read_bytes())["sources"]
    with tempfile.TemporaryDirectory(prefix="revision-qa-", dir=tmp) as name:
        work = Path(name)
        src, scratch = work / "src", work / "scratch"
        scratch.mkdir()
        for path, data in files.items():
            dest = src / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
            spec = pins[path.as_posix()]
            assert build.sha(dest.read_bytes()) == spec.get("after", spec["before"])
        # Extract pre-revision definitions from verified source text for equivalence tests.
        before = src / "before"
        before.mkdir()
        for name, spec in pins.items():
            path = Path(name)
            if path.name in ("service_bias48.py", "score113.py", "jscore113.py"):
                raw = build.local(build.ROOT / path).read_bytes()
                assert build.sha(raw) == spec["before"]
                (before / path.name).write_bytes(raw)
        # The builder must fail before reading sources from a substituted index.
        (scratch / "sources.json").write_text("{}", encoding="ascii")
        with patch.object(build, "HERE", scratch):
            try:
                build.prepare()
            except ValueError as exc:
                assert "Unexpected source index" in str(exc)
            else:
                raise AssertionError("Tampered index accepted")
        # First input is a support file. Only corrupt the temporary copy.
        first = next(iter(files))
        assert "after" not in pins[first.as_posix()]
        (src / first).write_bytes(files[first] + b"\n")
        with patch.object(build, "ROOT", src):
            try:
                build.prepare()
            except ValueError as exc:
                assert first.as_posix() in str(exc) and "Source revision differs" in str(exc)
            else:
                raise AssertionError("Tampered input accepted")
        (src / first).write_bytes(files[first])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", TEMP=str(scratch), TMP=str(scratch))
        statuses = []
        for suite in ("current", "legacy"):
            result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                                     str(here / "tests_review.py"), str(work), suite], env=env)
            statuses.append(result.returncode)
        for path, data in files.items():
            assert (src / path).read_bytes() == data
            original = build.local(build.ROOT / path).read_bytes()
            assert hashlib.sha256(original).hexdigest() == pins[path.as_posix()]["before"]
    print(f"Source integrity OK: {len(files)} inputs and outputs, two negative checks")
    if any(statuses):
        raise SystemExit(f"Test failures (current, legacy): {statuses}")


if __name__ == "__main__":
    run()
