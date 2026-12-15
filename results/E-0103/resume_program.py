"""Состояние и последовательное возобновление зарегистрированных фаз E-0103 из корня лаборатории."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def pending(phases=None):
    phases=read(ROOT/"phase-roster.json") if phases is None else phases
    remaining=[]
    for title,marker,script in phases:
        if (ROOT/marker).exists():
            read(ROOT/marker)
        else:
            remaining.append((title,marker,script))
    return remaining


def status():
    phases=read(ROOT/"phase-roster.json")
    rest=pending(phases)
    summaries=[read(file) for file in (ROOT/"runs").glob("*/*/summary.json")]
    print("Завершено фаз",len(phases)-len(rest),"из",len(phases),"замороженных учебных снимков",len(summaries),
          "максимум dev",max(s["dev"] for s in summaries),flush=True)
    if (ROOT/"verified-target.json").exists():
        target=read(ROOT/"verified-target.json")
        assert target["dev"]>=50 and target["n"]==100
        print("Подтверждена цель",target["dev"],flush=True)
    else:
        print("Следующая незавершённая фаза",rest[0][0] if rest else "записанная очередь исчерпана",flush=True)
    return rest


def ensure_idle():
    for path in (ROOT/"runs").glob("*/branch.lock"):
        with path.open("rb") as file:
            try:
                msvcrt.locking(file.fileno(),msvcrt.LK_NBRLCK,1)
            except OSError as err:
                raise RuntimeError(f"Ветвь выполняется: {path.parent.name}") from err
            msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)


def run_registered_phases():
    """Вызывать только под эксклюзивной блокировкой внешнего координатора."""
    with (ROOT/"dispatch-queue.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            _run_registered_phases()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def _run_registered_phases():
    from family_report import publish
    log=ROOT/"queue-upgrade"/"transitions.jsonl"
    log.parent.mkdir(exist_ok=True)
    while not (ROOT/"verified-target.json").exists():
        roster=(ROOT/"phase-roster.json").read_bytes()
        remaining=pending(json.loads(roster))
        if not remaining:
            return
        title,marker,script=remaining[0]
        ensure_idle()
        state=dict(time=datetime.now(timezone.utc).isoformat(),title=title,script=script,marker=marker,
                   roster=sha256(roster).hexdigest(),code=sha256((ROOT/script).read_bytes()).hexdigest())
        with log.open("a",encoding="utf-8") as file:
            file.write(json.dumps(dict(state,event="begin"),ensure_ascii=False)+"\n")
        print("Возобновляется",title,flush=True)
        subprocess.run([sys.executable,"-B","-u",str(ROOT/script)],check=True,
                       env=dict(os.environ, E0103_PHASE_REPORT="defer"))
        target=ROOT/"verified-target.json"
        receipt=target if target.exists() else ROOT/marker
        read(receipt)
        publish()
        with log.open("a",encoding="utf-8") as file:
            file.write(json.dumps(dict(state,event="end",time=datetime.now(timezone.utc).isoformat(),
                                       receipt=sha256(receipt.read_bytes()).hexdigest()),ensure_ascii=False)+"\n")
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"replay_leader.py")],check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="возобновить после остановки прежних процессов")
    args=parser.parse_args()
    remaining=status()
    if not args.resume or not remaining or (ROOT/"verified-target.json").exists():
        return
    lock_path=ROOT/"resume-program.lock"
    with lock_path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run_registered_phases()
            status()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=="__main__":
    main()
