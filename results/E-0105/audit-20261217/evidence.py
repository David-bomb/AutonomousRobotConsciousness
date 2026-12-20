"""Проверки только на сохранённых данных. Вывод ограничен каталогом аудита."""
from pathlib import Path
import hashlib
import json
import os
import sys

if not __debug__:
    raise RuntimeError("Run without -O")
OUT = Path(__file__).resolve().parent
E = OUT.parent
R = E.parent
D = R.parent
F, B, C = [R/name for name in ("E-0103", "E-0102", "E-0104")]
V = F/"review-20261216"
BROKEN = "grpo-g4-grpo-s95002-family-fixed"


def guard(event, args):
    if event not in {"open", "os.listdir", "os.scandir", "os.remove", "os.rename"}:
        return
    if isinstance(args[0], (bytes, str)):
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        q = p.as_posix().lower() + "/"
        if any(s in q for s in ("/maze/datasets/", "diverse-100", "validation-100", "owner-test-",
                "/e-0020/", "/official/", "/validation/", "/e-0102/result.json", "/e-0102/verification.json")):
            raise PermissionError(q)
        if event in {"os.remove", "os.rename"} or (event == "open" and
                (args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)) and p.parent != OUT):
            raise PermissionError(q)


sys.dont_write_bytecode = True
sys.addaudithook(guard)
sys.path.insert(0, str(F))


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    assert digest(path) == expected, path
    return path


def publish(name, result, script):
    payload = dict(audit=digest(Path(script)), guard=digest(Path(__file__)), **result)
    path = OUT/name
    if path.exists():
        assert read(path) == payload, f"Keep the earlier audit. Choose a new name for {path}"
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(name, digest(path))


L = read(checked(V/"lineage.json", "76c68bf2cdadc67db98d54d34844e563411219d1e2f5d714205579c9d162e278"))
W = L["weights"]
Q = read(checked(V/"resume-check.json", L["inputs"]["results/E-0103/review-20261216/resume-check.json"]))


def point(k):
    return (D/W[k]["path"]).parent


def events():
    path = checked(F/"events.jsonl", Q["E0103"]["inventory"]["events"])
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)
