"""Проверка CRC и привязок без загрузки pickle и без вызовов тренера."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import io
import json
import zipfile
import zlib

from evidence import BROKEN, C, E, F, Q, R, W, checked, digest, events, point, publish, read


def compressed(path):
    # Дойти до конца потока, чтобы проверить CRC и размер в конце gzip.
    with gzip.open(path, "rb") as stream:
        while stream.read(1024 * 1024):
            pass


def legacy():
    path = R/"E-0095/legacy-checkpoints.json"
    registry = read(checked(path, Q["inputs"]["results/E-0095/legacy-checkpoints.json"]))["blocks"]
    counts = Counter()
    for name, binding in registry.items():
        folder = R/name
        assert folder.is_relative_to(R) and ".." not in folder.parts
        primary = "registered.json" if (folder/"registered.json").is_file() else "plan.json"
        files = ["state.pt.gz", "train.jsonl", primary]
        files.extend(k for k in ("initial.json", "short-maps.json") if (folder/k).is_file())
        h = sha256(b"".join(bytes.fromhex(digest(folder/f)) for f in files))
        assert h.hexdigest() == binding, name
        compressed(folder/"state.pt.gz")
        counts[name.split("/")[0]] += 1
    assert sum(counts.values()) == 541
    return dict(blocks=counts, registry=digest(path))


def new_blocks():
    states = {}
    for branch in ["common", "frozen", "adaptive", "A/scratch", "B/scratch"]:
        strict = "/" in branch
        root = (E if strict else C)/branch
        for i in range(1 if strict or branch == "common" else 7, 7 if branch == "common" else 13):
            folder = root/f"b{i:02}"
            summary = read(folder/("train-result.json" if strict else "summary.json"))
            state = checked(folder/"state.pt.gz", summary["state_sha256"])
            checked(folder/"train.jsonl", summary["tape_sha256"])
            checked(folder/"weights.pt", summary["sha256"])
            compressed(state)
            if strict:
                saved = read(E/"verified.json")["blocks"][i-1]
                checked(folder/"waves.jsonl", saved["trace"])
                assert [saved["tape"], saved["weights"]] == [summary["tape_sha256"], summary["sha256"]]
            else:
                saved = read(C/"verification.json")["blocks"][f"{branch}/b{i:02}"]
                assert all(saved[k] == summary[k] for k in ("sha256", "state_sha256", "tape_sha256"))
            states[folder.relative_to(R).as_posix()] = summary["state_sha256"]
    assert len(states) == 42
    return states


def online():
    starts = defaultdict(list)
    measured = defaultdict(list)
    for row in events():
        if row["event"] == "train-start":
            starts[row["folder"]].append([row.get("budget"), row["commands"]])
        if row["event"] == "measured":
            folder = F/row["folder"]
            assert folder.parent.parent == F/"runs" and folder.name.isdecimal()
            key = folder.parent.relative_to(F).as_posix()
            measured[key].append(row)
    assert set(measured) == set(starts) and len(measured) == 2281
    indexes = {}
    errors = {}
    extra = {}
    names = ("groups", "commands", "updates")
    for key in sorted(measured):
        rows = measured[key]
        parent = F/key
        if len(starts[key]) != len(rows):
            extra[key] = dict(starts=starts[key], closed=[v["commands"] for v in rows])
        state = parent/"state.pt"
        progress = parent/"progress.json"
        raw = state.read_bytes()
        indexes[key] = [sha256(raw).hexdigest(), digest(progress)]
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as file:
                bad = file.testzip()
                if bad:
                    errors.setdefault(key, []).append(bad)
        except (zipfile.BadZipFile, OSError) as exc:
            errors.setdefault(key, []).append(type(exc).__name__)
        try:
            info = read(progress)
            if not all(info[k] == rows[-1][k] for k in names):
                errors.setdefault(key, []).append("progress vs last measurement")
        except (json.JSONDecodeError, KeyError) as exc:
            errors.setdefault(key, []).append(type(exc).__name__)
    for v in Q["E0103"]["leaders"]:
        parent = (F/Q["points"][v["name"]]).parent
        assert indexes[parent.relative_to(F).as_posix()][0] == v["state"]
    preps = {}
    for k, v in W.items():
        if v.get("driver") and not v.get("track") and v["budget"]:
            path = point(k).parent/"state.pt"
            with zipfile.ZipFile(path) as file:
                assert file.testzip() is None, k
            preps[k] = digest(path)
    return dict(branches=len(indexes), frozen=sum(map(len, measured.values())), errors=errors,
                ordered_state_progress_index=sha256(json.dumps(indexes, sort_keys=True).encode()).hexdigest(),
                extra_starts=extra, preparation_crc=preps)


def damage():
    result = {}
    for file in ("state.pt", "progress.json"):
        path = F/"runs"/BROKEN/file
        assert not path.read_bytes().strip(b"\0")
        result[path.relative_to(R).as_posix()] = dict(zeros=path.stat().st_size)
    for rel in ["A/scratch/b07/state.pt.gz", "B/scratch/b06/state.pt.gz", "A/scratch/b06/stage/plan.json",
                "A/scratch/b07/train.jsonl", "B/scratch/b06/train.jsonl", "B/scratch/b06/waves.jsonl"]:
        path = E/"recovery-220405"/rel
        raw = path.read_bytes()
        info = dict(bytes=len(raw), trailing_zeros=len(raw)-len(raw.rstrip(b"\0")))
        if path.suffix == ".gz":
            try:
                compressed(path)
            except (OSError, EOFError, zlib.error) as exc:
                info["rejected"] = type(exc).__name__
            assert "rejected" in info
        result[path.relative_to(R).as_posix()] = info
    return result


if __name__ == "__main__":
    print("CRC, progress")
    runs = online()
    print("E-0103", runs["branches"], runs["errors"])
    result = dict(online=runs, legacy=legacy(), new=new_blocks(), damaged=damage())
    print(result["legacy"]["blocks"], len(result["new"]))
    publish("inventory.json", result, __file__)
