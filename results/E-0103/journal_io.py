"""Запись событий и восстановление незаконченного последнего объекта JSONL."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import msvcrt
import os
from uuid import uuid4


def rows(path, *, allow_tail=False):
    if path.exists():
        with path.open("rb") as stream:
            for number,line in enumerate(stream,1):
                try:
                    yield json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if allow_tail and not line.endswith(b"\n"):
                        return
                    exc.add_note(f"{path}, record {number}")
                    raise


def _repair_tail(path):
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1)==b"\n":
            return
        # A crash may leave valid JSON without its newline, or a partial object.
        # Validate every complete line before changing anything.
        stream.seek(0)
        for line in stream:
            if line.endswith(b"\n"):
                json.loads(line)
        try:
            json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            backup=path.with_name(f"{path.name}.partial-{uuid4().hex}")
            with backup.open("xb") as out:
                out.write(line)
                out.flush()
                os.fsync(out.fileno())
            stream.truncate(stream.tell()-len(line))
        else:
            stream.write(b"\n")


@contextmanager
def writer(path):
    # The events file is shared by different branch locks and preparation phases.
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name(path.name+".lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        try:
            _repair_tail(path)
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def append(path,row):
    with path.open("a",encoding="utf-8") as out:
        out.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")


def measurements(path, labels):
    entries={}
    for item in rows(path):
        if item["event"] not in labels:
            continue
        key=item["folder"]
        if key in entries:
            raise ValueError(f"Duplicate measured event for {key}")
        entries[key]={k:v for k,v in item.items() if k not in ("time","folder","event")}
    return entries


def record(root,folder,label,info,*,recover=False):
    path=root/"events.jsonl"
    key=folder.relative_to(root).as_posix()
    with writer(path):
        if recover:
            saved=measurements(path,{label}).get(key)
            if saved is not None:
                if saved!=info:
                    raise ValueError(f"Duplicate or conflicting measured event for {key}")
                return
        row=dict(time=datetime.now(timezone.utc).isoformat(),folder=key,event=label,**info)
        append(path,row)
    print(row,flush=True)
