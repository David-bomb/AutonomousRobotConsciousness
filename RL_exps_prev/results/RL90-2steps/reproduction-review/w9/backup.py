"""Snapshot published W9 bytes. Restore material into a new empty directory with --restore PATH."""
from hashlib import sha1, sha256
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
DIP = Path("C:/Users/David/University/Diplom")
RL = DIP / "results/RL90-2steps"
ZIP = HERE / "rollback.zip"
MANIFEST = HERE / "original-sha256.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(DIP), *args])


def digest(raw):
    return sha256(raw).hexdigest()


def blob(raw):
    return sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def inventory():
    paths = set()
    reg = json.loads((RL/"wave9-candidates.json").read_bytes())
    for rel, expected in reg["dependency_hashes"].items():
        path = DIP/rel
        if digest(path.read_bytes()) != expected:
            raise ValueError(path)
        paths.add(path)
    for name in ("wave4", "wave9", "wave9-control", "first-central", "fresh-seven-runs/wave4-0"):
        paths.update(f for f in (RL/name).rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    for name in ("wave9-plan.json", "wave9-candidates.json", "wave9-decision.json",
                 "wave9-journal-replay.json", "development-seven/manifest.json", "first_combined.py"):
        paths.add(RL/name)
    for name in ("first-head.pt", "fit-report.json", "freeze.json", "training-samples.zip",
                 "physical-episodes.zip", "train_select.py", "trials.py"):
        paths.add(RL/"transfer/first-choice"/name)
    paths.add(RL/"transfer/topology/experiment/fit_prior.py")
    return sorted(paths)


def create():
    commit = git("rev-parse", "HEAD").decode().strip()
    tree = {}
    for line in git("ls-tree", "-rz", commit).split(b"\0"):
        if line:
            info, path = line.split(b"\t", 1)
            tree[path.decode()] = info.split()[2].decode()
    records = {}
    with zipfile.ZipFile(ZIP, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for file in inventory():
            name = file.relative_to(DIP).as_posix()
            raw = file.read_bytes()
            entry = dict(bytes=len(raw), sha256=digest(raw))
            if file.suffix in (".pt", ".bin", ".dll") or tree.get(name) != blob(raw):
                archive.writestr(name, raw)
                entry["storage"] = "zip"
            else:
                entry.update(storage="git", blob=tree[name])
            records[name] = entry
    manifest = dict(diplom=str(DIP), commit=commit, archive_sha256=digest(ZIP.read_bytes()), files=records)
    with MANIFEST.open("x", encoding="utf8") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
    verify()


def verify(dest=None):
    m = json.loads(MANIFEST.read_bytes())
    if digest(ZIP.read_bytes()) != m["archive_sha256"]:
        raise ValueError("Rollback archive differs")
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(ZIP) as arc, subprocess.Popen(["git","-C",str(DIP),"cat-file","--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cat:
        for name, item in m["files"].items():
            if item["storage"] == "zip":
                raw = arc.read(name)
            else:
                cat.stdin.write((item["blob"]+"\n").encode())
                cat.stdin.flush()
                _, kind, n = cat.stdout.readline().split()
                if kind != b"blob":
                    raise ValueError(name)
                raw = cat.stdout.read(int(n))
                if cat.stdout.read(1) != b"\n":
                    raise ValueError(name)
            if len(raw) != item["bytes"] or digest(raw) != item["sha256"]:
                raise ValueError(name)
            if dest is not None:
                path = (dest/name).resolve()
                if not path.is_relative_to(dest.resolve()):
                    raise ValueError(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        cat.stdin.close()
    print("verified recoverable files",len(m["files"]),"zip bytes",ZIP.stat().st_size,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    verify(args.restore) if args.verify or args.restore else create()
