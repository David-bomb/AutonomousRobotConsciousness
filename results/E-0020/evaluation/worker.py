"""Один процесс получает только девять полей BlindView и возвращает имена Move."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import sysconfig


def install_io_guard(runtime, bundle, dependencies):
    # Дополнительная граница для проверенного кода. Разрешены только чтения.
    # Этим перехватчиком Python нельзя доказать безопасность произвольного native-кода.
    library_roots = {Path(p).resolve() for k, p in sysconfig.get_paths().items()
                     if k in {"stdlib", "platstdlib", "purelib", "platlib"}}
    library_roots.add((Path(sys.base_prefix) / "DLLs").resolve())
    allowed_files = {p.resolve() for base in (bundle, runtime) for p in base.rglob("*") if p.is_file()}
    native = {(bundle / rel).resolve(): entry for rel, entry in dependencies.items()}

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                raise PermissionError("Открытие дескрипторов из политики запрещено")
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            resolved = Path(os.fsdecode(path)).resolve()
            if writing or not (resolved in allowed_files or any(resolved.is_relative_to(r) for r in library_roots)):
                raise PermissionError("Чтение разрешено только из зафиксированного пакета и библиотек Python")
        elif event == "ctypes.dlopen":
            name, = args
            if not isinstance(name, str) or not Path(name).is_absolute() or Path(name).resolve() not in native:
                raise PermissionError("Библиотека отсутствует в заморозке")
            library = Path(name).resolve()
            if hashlib.sha256(library.read_bytes()).hexdigest() != native[library]["sha256"]:
                raise PermissionError("SHA-256 библиотеки изменился перед загрузкой")
        elif event == "ctypes.dlsym":
            library, name = args
            path = getattr(library, "_name", None)
            if not isinstance(path, str) or name not in native.get(Path(path).resolve(), {}).get("symbols", ()):
                raise PermissionError("Экспорт отсутствует в аудите библиотеки")
        elif event in {"subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn",
                       "os.posix_spawn", "os.fork", "os.forkpty", "os.remove", "os.rename", "os.rmdir",
                       "os.mkdir", "os.link", "os.symlink", "os.truncate", "os.chmod", "os.chdir",
                       "socket.__new__", "socket.connect", "ctypes.dlsym/handle"}:
            raise PermissionError(f"Операция недоступна при выводе: {event}")

    sys.addaudithook(audit)


def main():
    import numpy as np
    import numpy.ctypeslib
    import scipy.ndimage
    import torch

    runtime = Path(__file__).resolve().parent
    bundle = runtime.parent / "bundle"
    sys.path.insert(0, str(runtime))
    from maze.interface import Move
    import policy
    from policy import BlindView
    sys.modules["results.E-0018.policy"] = policy

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(1, str(bundle))
    install_io_guard(runtime, bundle, json.loads(sys.argv[2]))
    from policy_impl import load_policy

    with torch.inference_mode():
        decide = load_policy(bundle / sys.argv[1])
        if not callable(decide):
            raise TypeError("load_policy должен вернуть callable(BlindView)")
        for line in sys.stdin.buffer:
            memory, window, pos, dx, dy, fuel_distance, repair_distance, last, moved = json.loads(line)
            view = BlindView(tuple(memory), tuple(window), tuple(pos), dx, dy, fuel_distance,
                             repair_distance, Move[last] if last is not None else None, moved)
            move = decide(view)
            if type(move) is not Move:
                raise TypeError("Политика должна вернуть штатный Move")
            print(move.name, flush=True)


if __name__ == "__main__":
    main()
