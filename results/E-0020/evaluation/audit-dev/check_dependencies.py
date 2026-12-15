"""Проверка загрузки пакетов I/R/S с пустым stdin. Среда и карты не используются."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import evaluate as e


def main():
    cases = {"itinerary": "runs/I02/frozen.pt", "resource": "runs/R02T/step-8.pt",
             "spatial": "runs/E20-S01/u4.pt"}
    for branch, weight in cases.items():
        src = e.EXPERIMENT / branch
        files = {"policy_impl.py": src/"policy_impl.py", "weights.pt": src/weight}
        native = {}
        if branch == "spatial":
            files.update({p: src / p for p in ("spatial.dll", "spatial.cpp")})
            built = EVAL / "audit-dev/native-build/spatial.dll"
            assert e.sha(built.read_bytes()) == e.sha(files["spatial.dll"].read_bytes())
            native = {"spatial.dll": {"source":"spatial.cpp", "symbols":["spatial_fields"],
                      "review":"Чистая функция полей, MSVC 2019 /Brepro. Повторная сборка побайтово совпала."}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inbox = root / "inbox/example"
            inbox.mkdir(parents=True)
            digests = {}
            for name, source in files.items():
                raw = source.read_bytes()
                (inbox/name).write_bytes(raw)
                digests[name] = hashlib.sha256(raw).hexdigest()
            spec = {"weights":"weights.pt", "files":digests, "native_libraries":native, "reviewer":"dev-audit",
                    "contract_review":"Проверка совместимости загрузчика без среды и наблюдений",
                    "decision_rule":"Детерминированный CPU argmax", "journal_run":"input-free preflight",
                    "manifest_sha256":"0"*64, "validation_sha256":"0"*64}
            e.write_new(inbox/"freeze.json",spec)
            with patch.object(e,"HERE",root), contextlib.redirect_stdout(io.StringIO()):
                e.register("example")
            snapshot = root/"frozen/example"
            symbols = {k:{"symbols":v["symbols"], "sha256":digests[k]} for k,v in native.items()}
            command = [sys.executable,"-X","utf8","-I","-B",str(snapshot/"runtime/worker.py"),
                       "weights.pt",json.dumps(symbols)]
            process = subprocess.run(command, input=b"", capture_output=True, timeout=60, cwd=snapshot/"bundle",
                                     env={**os.environ,"CUDA_VISIBLE_DEVICES":"","TORCH_FORCE_WEIGHTS_ONLY_LOAD":"1"})
            if process.returncode:
                raise RuntimeError(process.stderr.decode("utf-8", errors="replace"))
            assert not process.stdout
            print(branch, "loaded; 0 observations", digests["policy_impl.py"], flush=True)


if __name__ == "__main__":
    main()
