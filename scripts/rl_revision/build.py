"""Assemble the reviewed drivers in an empty tree. Never import an experiment here."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]
INDEX_SHA = "82b351e623df0d5d21b1fa8eb6facfc42d75a6b1b48623aca45d1c1a7569775b"
# Inclusive source lines in the SHA-pinned inputs. An empty range inserts text.
# @name inserts an entire top-level function or class from fixes.py.
CHANGES = {
    "ppo66.py": [
        (40, 39, """@initial_ratio_error

"""),
        (48, 48, """    if len(actions) != len(advantages):
        raise ValueError("Wrong number of PPO advantages")
    initial_error, checked = initial_ratio_error(net, data, actions, old, tensors)"""),
        (82, 82, """          gradient=grad,delta=delta,physical=shift,max_initial_ratio_error=initial_error,
          initial_ratio_steps=checked,adam_steps=n_adam,"""),
    ],
    "common.py": [
        (87, 95, """@journal_patch


@event_bytes


@preview_events


@reconcile_journal"""),
        (102, 103, "    reconcile_journal(JOURNAL, HERE, journal_row, True, addition=record)"),
    ],
    "close_report.py": [
        (3, 4, """from common import (HERE, JOURNAL, ROOT, SIZES, VALID, VALID_HASH, digest, event, journal_row,
                    lines, nomination_for, read, save, verified_matrix,
                    event_bytes, preview_events, reconcile_journal)"""),
        (57, 76, """def verify_journal(*, repair_close=False):
    return reconcile_journal(JOURNAL, HERE, journal_row, repair_close)"""),
        (87, 87, '    records, _ = preview_events(event_bytes(HERE / "events.jsonl"))'),
        (94, 94, ""),
    ],
    "series.py": [
        (82, 82, """@TrainingTape


def snapshot(path,learner,deck,covered,steps,records_size,*,initial,writer=None):"""),
        (86, 86, """    prefix = digest(track) if writer is None else writer.binding(track, records_size)
    binding = checkpoint_binding(path.parent, initial, prefix)"""),
        (202, 201, "    TrainingTape.check_path(track)"),
        (211, 210, "    offset, prefix = 0, None"),
        (214, 214, """        offset = state["records_size"]
        restore_tape(track, offset)
        prefix = TrainingTape.resume_prefix(track, state, digest)"""),
        (217, 216, "    writer = TrainingTape(track, offset, prefix, ensure_ascii=False)"),
        (225, 227, """        writer.append(records)
        covered.update(record["name"] for record in records)"""),
        (233, 233, "            snapshot(ctl, learner, deck, covered, local, writer.size, initial=initial, writer=writer)"),
        (236, 235, "    tape_hash = writer.verify(digest)"),
        (241, 241, "                 covered=sorted(covered),weights=digest(frozen),state=digest(ctl),tape_sha256=tape_hash)"),
    ],
    "paired.py": [
        (39, 38, "from series import TrainingTape"),
        (194, 193, "    TrainingTape.check_path(tape)"),
        (208, 207, "    state = None"),
        (218, 217, """    prefix = TrainingTape.resume_prefix(tape, state, digest) if state is not None else None
    writer = TrainingTape(tape, offset, prefix)"""),
        (228, 231, """        writer.append(rides)
        trainer.snapshot(snapshot, model, deck, seen, used, writer.size, initial=initial, writer=writer)
    tape_hash = writer.verify(digest)"""),
        (241, 241, "                 state_sha256=digest(snapshot), tape_sha256=tape_hash, mean_return=sum("),
    ],
    "generations.py": [
        (92, 91, """@record_restart

"""),
        (98, 97, "        self.unfinished = []"),
        (169, 172, """        self.unfinished = []
        grouped = {}
        for p in sorted(self.path.glob("*-*")):
            if not p.name[:6].isdecimal():
                continue
            require(not p.is_symlink() and not p.is_junction(), "Redirected generation")
            if not p.is_dir():
                continue
            marker = p / "COMMIT"
            try:
                marker.lstat()
            except FileNotFoundError:
                self.unfinished.append(p.name)
                continue
            require(not marker.is_symlink(), "Redirected COMMIT")
            grouped.setdefault(int(p.name[:6]), []).append(p)"""),
        (193, 193, "        if (grouped or self.unfinished) and parent is None:"),
    ],
    "train106.py": [
        (11, 11, "from generations import Store, bind, parts, read, require, put, pack, record_restart"),
        (126, 131, """            position = log.recover()
            require(position is not None, "Missing generation. Bare legacy checkpoint refused.")
            learner, s, h = record_restart(
                parent / "restarts", position, log.rejected, log.unfinished, bind, put, pack,
                lambda state: install(torch, engine, state))
            progress("loaded", branch=label, seq=position.receipt["seq"], key=position.key,
                     rejected=log.rejected, unfinished=log.unfinished, **position.end)"""),
    ],
    "engine112.py": [
        (81, 80, """

@check_group_map


@check_group_members

"""),
        (85, 84, """    if meta['unit'] in ('commands', 'groups'):
        require(type(meta['width']) is int and meta['width'] > 0, 'group width')"""),
        (92, 98, """        draws = state['queue']['i']
        require(type(draws) is int and len(rows) == draws * meta['width'], 'draws')
        if meta['width'] > 1:
            check_group_members(rows, meta['width'], draws)
        require(set(meta['current']) <= {r['name'] for r in rows}, 'coverage')
        require(state['counters']['updates'] > meta['start']['updates'], 'no update')"""),
        (107, 106, "            require(type(row['group']) is int, 'group index')"),
        (108, 107, """            if meta['width'] > 1:
                check_group_map(row['rides'])"""),
    ],
    "service_head_training.py": [
        (236, 235, """@run_service_candidates

"""),
    ],
    "score113.py": [
        (136, 136, "def rides(net, pairs, fixed=None, *, predict=None):"),
        (141, 140, """    if predict is None:
        predict = forward"""),
        (153, 153, "        for v,l in zip(new,predict(net,new),strict=True):"),
    ],
    "jscore113.py": [
        (3, 3, ""),
        (5, 5, ""),
        (99, 140, """def rides(api, net, pairs, fixed=None):
    return sc.rides(net, pairs, fixed, predict=lambda model, views: j.predict(api, model, views))"""),
    ],
}

SERVICE_MAIN = """def main():
    head.run_service_candidates(head, window, OUT, PREVIOUS, ONLINE_COLS, ONLINE, TARGET,
                                SEED, register, nominate)"""


def require(value, message):
    if not value:
        raise ValueError(message)


def local(path):
    require(path.is_absolute() and ".." not in path.parts and not path.drive.startswith("\\\\")
            and path.resolve() == path, f"Noncanonical path: {path}")
    for p in (path, *path.parents):
        require(not p.is_junction() and not p.is_symlink(), f"Redirected path: {path}")
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def definitions(text):
    lines = text.splitlines()
    return {f.name: "\n".join(lines[f.lineno - 1:f.end_lineno]) for f in ast.parse(text).body
            if isinstance(f, (ast.FunctionDef, ast.ClassDef))}


def service_changes(text):
    tree = ast.parse(text)
    main, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main"]
    edits = []
    # A few drivers also use patch outside main. Keep these imports.
    if not any(isinstance(f, ast.Name) and f.id == "patch" and
               not main.lineno <= f.lineno <= main.end_lineno for f in ast.walk(tree)):
        n = text.splitlines().index("from unittest.mock import patch") + 1
        edits.append((n, n, ""))
    return edits + [(main.lineno, main.end_lineno, SERVICE_MAIN)]


def assemble(path, text, fragments):
    lines = text.splitlines()
    changes = CHANGES.get(path.name)
    if changes is None:
        require(path.parent.name == "E-0103" and path.name.startswith("service_"), path)
        changes = service_changes(text)
    result = []
    pos = 0
    for start, end, patch in changes:
        require(pos < start <= end + 1 <= len(lines) + 1, f"Bad edit: {path}:{start}")
        result.extend(lines[pos:start - 1])
        if patch:
            for line in patch.split("\n"):
                result.append(fragments[line[1:]] if line.startswith("@") else line)
        pos = end
    result.extend(lines[pos:])
    return ("\n".join(result) + "\n").encode("utf-8")


def prepare():
    """Check every input and generated file before creating any output."""
    raw_spec = local(HERE / "sources.json").read_bytes()
    require(sha(raw_spec) == INDEX_SHA, "Unexpected source index")
    spec = json.loads(raw_spec)
    helpers = local(HERE / "fixes.py").read_bytes()
    require(sha(helpers) == spec["fixes_sha256"], "Changed helpers")
    fragments = definitions(helpers.decode("utf-8"))
    files = {}
    seen = set()
    for name, pins in spec["sources"].items():
        path = Path(name)
        require(name == path.as_posix() and name.casefold() not in seen and
                (name == "results/E-0018/data/generate.py" or
                 re.fullmatch(r"(?:results/E-\d{4}/(?:audit/)?|maze/)[\w-]+\.py", name)), name)
        seen.add(name.casefold())
        raw = local(ROOT / path).read_bytes()
        require(sha(raw) == pins["before"], f"Source revision differs: {name}")
        if "after" in pins:
            raw = assemble(path, raw.decode("utf-8-sig"), fragments)
            require(sha(raw) == pins["after"], f"Unexpected build: {name}")
        compile(raw, name, "exec", dont_inherit=True)
        files[path] = raw
    require(len(files) == spec["files"] and sum("after" in v for v in spec["sources"].values()) == 31,
            "Incomplete source list")
    return files


def build(destination):
    files = prepare()
    if destination is None:
        print(f"Verified {len(files)} Python sources including 31 revised files")
        return
    require(destination.is_absolute(), "Use an absolute local destination")
    target = local(destination)
    if target.is_relative_to(ROOT):
        require(target.parent == ROOT / "tmp", "Use a new child of tmp inside Diplom")
    require(target.parent.is_dir() and not os.path.lexists(target), "Destination must be new")
    target.mkdir()
    for name, data in files.items():
        path = target / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with local(path).open("xb") as out:
            out.write(data)
        require(path.read_bytes() == data, f"Write failed: {name}")
    # A partial directory has no final list. Never resume or overwrite a partial build.
    with (target / "SHA256SUMS").open("xb") as out:
        for name, data in files.items():
            out.write(f"{sha(data)}  {name.as_posix()}\n".encode("utf-8"))
    print(f"Built {len(files)} Python sources in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for a source-only build")
    build(parser.parse_args().output)
