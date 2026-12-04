"""Наблюдает за конкретным процессом серии и обновляет отчёт по готовым опытам."""
import ctypes
import json
import subprocess
import sys
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
VALIDATIONS = HERE.parent / "E-0020/evaluation/runs"


def published():
    return tuple(sorted(str(p) for pattern, root in (
        ("*/result.json", RUNS), ("c94-*/complete.json", VALIDATIONS),
        ("*-decision.json", HERE / "registrations"), ("stop.json", HERE)
    ) for p in root.glob(pattern)))


def refresh(final=False):
    for args in (["audit_runs.py"], ["report.py"], ["audit_runs.py", "--completion"] if final else []):
        if args:
            subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE / args[0]), *args[1:]], check=True)


def report_progress():
    current = [p for p in RUNS.glob("*/config.json") if not
               any((p.parent / f).exists() for f in ("result.json", "interrupted.json"))]
    if current:
        run = current[-1].parent
        progress = run / "progress.json"
        count = json.loads(progress.read_bytes())["steps"] if progress.is_file() else 0
        print(f"Учебные команды {run.name}: {count}", flush=True)
    else:
        active = [p for p in VALIDATIONS.glob("c94-*/started.json")
                  if not any((p.parent / f).exists() for f in ("complete.json", "failed.json"))]
        if active:
            out = active[-1].parent
            print(f"Валидация {out.name}: начато карт {sum(1 for _ in out.glob('map-*.jsonl'))}", flush=True)


def main():
    owner = json.loads((HERE / "driver.json").read_bytes())
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x1000, False, owner["pid"])
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        birth = ((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime) / 10**7 - 11644473600
        if abs(birth - datetime.fromisoformat(owner["start"]).timestamp()) > 60:
            raise RuntimeError("PID принадлежит другому запуску")
        last = None
        while True:
            state = kernel.WaitForSingleObject(handle, 0)
            if state not in (0, 258):
                raise ctypes.WinError(ctypes.get_last_error())
            current = published()
            if last != current or state == 0:
                refresh(final=state == 0)
                last = current
            if state == 0:
                if not (HERE / "stop.json").exists():
                    raise RuntimeError("Драйвер завершился до условия остановки серии")
                return
            report_progress()
            state = kernel.WaitForSingleObject(handle, 45000)
            if state not in (0, 258):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
