"""Verify the saved J evidence on CPU, without collecting data or issuing actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[2]
EXPERIMENT = HERE.parent
MANIFEST = "f3057c94180c379991b05fda88eb51507ddbef4329a5e97957f64adbdcbe198d"
REPORT = "bc61a9082335759f575aeb152226f68fa8331ba8bdd1ba934f400cc80574d64b"
PACKAGE = ("README.md", "manifest.json", "verify_audit.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local(path):
    require(path.is_absolute() and ".." not in path.parts and not path.drive.startswith("\\\\")
            and path.resolve() == path, f"Not a canonical local path: {path}")
    for p in (path, *path.parents):
        require(not p.is_symlink() and not p.is_junction(), f"Redirected path: {p}")
    return path


def inventory():
    require(local(HERE) == ROOT / "results/E-0113/delivery-j-02", "Keep the project layout")
    raw = (local(HERE / "manifest.json")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "Wrong J audit manifest")
    manifest = json.loads(raw)
    entries = list(manifest["runtime_files"].items()) + list(manifest["audit_files"].items())
    require(manifest["inputs"] == len(entries) == 222 and
            len({k.casefold() for k, _ in entries}) == 222, "Missing or duplicate inputs")
    files = {}
    for name, expected in entries:
        part = Path(name)
        require(not part.anchor and ".." not in part.parts and ":" not in name and
                part.as_posix() == name and not (ROOT / part).is_relative_to(HERE), name)
        path = local(ROOT / part)
        require(path.is_file() and digest(path) == expected, f"Missing or changed: {name}")
        files[path] = expected
    require(files[ROOT / manifest["report"]] == REPORT, "Wrong reference report")
    return files


def export(files, target):
    target = local(target.absolute())
    if target.is_relative_to(ROOT):
        require(target.parent == ROOT / "tmp", "Within Diplom use a fresh child of tmp")
    require(target.parent.is_dir() and not os.path.lexists(target), "Destination must be new")
    checks = local(HERE / "SHA256SUMS")
    entries = checks.read_text("ascii").splitlines()
    package = {p: digest(local(HERE / p)) for p in PACKAGE}
    require(entries == [f"{h}  {p}" for p, h in package.items()], "Audit tools changed")
    sources = {**files, **{HERE / k: v for k, v in package.items()}, checks: digest(checks)}
    target.mkdir()
    for src, expected in sources.items():
        dest = target / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as stream, local(dest).open("xb") as out:
            shutil.copyfileobj(stream, out)
        require(digest(dest) == expected, f"Incomplete export: {dest}")
    print(f"Copied {len(sources)} files to {target}")


def verify(files):
    """Install the original report fence plus a strict allowlist for this delivery."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parents = {q for p in files for q in p.parents if q.is_relative_to(ROOT)}
    env = Path(sys.prefix).resolve()

    def guard(event, args):
        if event in ("subprocess.Popen", "os.system", "socket.connect"):
            raise PermissionError(event)
        if event not in ("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename",
                         "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate"):
            return
        for name in args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1]:
            if not isinstance(name, (bytes, str)):
                continue
            path = Path(os.path.abspath(os.fsdecode(name)))
            if not path.is_relative_to(ROOT):
                continue
            if event == "open":
                if args[2] & (os.O_CREAT | os.O_RDWR | os.O_WRONLY | os.O_TRUNC):
                    raise PermissionError(path)
                if path in files or path.is_relative_to(env):
                    continue
            if event in ("os.listdir", "os.scandir") and (path in parents or path.is_relative_to(env)):
                continue
            raise PermissionError(path)

    sys.addaudithook(guard)
    sys.path.insert(0, str(EXPERIMENT))
    import scope113 as s
    require(s.D == ROOT, "Wrong project root")
    s.install("report")
    import jcheck113
    import jproof113
    import report_j113
    import torch
    torch.set_num_threads(1)

    jcheck113.verified(s.digest(EXPERIMENT / "checks/j-first-01/passed.json"))
    pair = s.read(EXPERIMENT / "confirm/j-transfer--check-j-transfer.json")
    left, right = (jproof113.receipt(*pair[k]) for k in ("left", "right"))
    require((left["id"], right["id"]) == ("j-transfer", "check-j-transfer") and
            (left["mode"], right["mode"]) == ("candidate", "repeat"), "Wrong repeat")
    jproof113.matched(left, right)
    require(len(left["blocks"]) == 5 and all(left[k] == pair[k] for k in ("blocks", "panel", "learn")),
            "Wrong repeat proof")

    report = EXPERIMENT / "reports/series-j.json"
    pins = s.read(report)["pins"]

    def compare(path, obj):
        require(path == report and s.pack(obj) == report.read_bytes() and digest(path) == REPORT,
                "Regenerated report differs")
        return REPORT

    # Keep all checks in emit, replacing only publication of the already archived report.
    with patch.object(s, "put", side_effect=compare) as publish:
        report_j113.emit(pins["seal"], *pins["verified"], pins["comparison"], *pins["diagnoses"])
        publish.assert_called_once()
    require(s.READS == {s.LABELS, s.M1} and not torch.cuda.is_initialized(), "Wrong scope")
    print("Verified both pilots, all five repeat blocks and the byte-identical report.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--hashes-only", action="store_true", help="Verify the 222 inputs without PyTorch")
    mode.add_argument("--export", type=Path, help="Copy the verified inputs and audit tools to a new local folder")
    args = cli.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "Run with -I -B and without -O")
    files = inventory()
    print(f"Verified {len(files)} inputs", flush=True)
    if args.export is not None:
        export(files, args.export)
    elif not args.hashes_only:
        verify(files)


if __name__ == "__main__":
    main()
