"""Run G03 through the public factory and identify workspace runtime dependencies by hash."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path("C:/Users/David/University/Diplom")
EXP = ROOT / "results/E-0049"
captured = set()


def record(event, args):
    if event not in {"open", "ctypes.dlopen"} or not args or not isinstance(args[0], (str, bytes)):
        return
    if isinstance(args[0], bytes):
        return
    path = Path(args[0])
    if not path.is_absolute() or not path.is_relative_to(ROOT) or path.is_relative_to(ROOT / "venv"):
        return
    if path.suffix.lower() == ".pyc":
        try:
            path = Path(importlib.util.source_from_cache(str(path)))
        except ValueError:
            return
    if path.suffix.lower() in {".py", ".pt", ".dll", ".pyd"}:
        captured.add(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ins = json.loads((EXP / "runs/G02/inputs.json").read_bytes())
    for name,value in ins["code"].items():
        assert sha(EXP / name) == value, name
    scores = (EXP / "runs/G02/scores.jsonl").read_bytes().splitlines()
    assert [json.loads(s)["tag"] for s in scores] == ["rl-16","rl-32","rl-64"]
    sys.addaudithook(record)
    from verify_e49 import main as replay
    sys.argv[1:] = ["G03"]
    result = replay()
    files = sorted(captured.copy())
    manifest = {str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}
    path = EXP / "evaluation/G03/runtime-inputs.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump({"inputs":manifest, "torch":str(sys.modules["torch"].__version__),
                   "sources_G02":ins["code"], "verifier_wrapper":sha(Path(__file__))}, file, indent=2)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
