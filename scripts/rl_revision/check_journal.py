"""Read the E-0095 journal and its event log as text only. Never resolve an artifact."""
import ast
import json
from pathlib import Path
import sys


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise SystemExit("Use python -I -B -X utf8 check_journal.py")
    here = Path(__file__).absolute().parent
    sys.path.insert(0, str(here))
    import build

    # Compile just the two pure functions from the same verified output as build.py.
    raw_spec = build.local(here / "sources.json").read_bytes()
    assert build.sha(raw_spec) == build.INDEX_SHA
    index = json.loads(raw_spec)
    name = Path("results/E-0095/common.py")
    pins = index["sources"][name.as_posix()]
    common = build.local(build.ROOT / name).read_bytes()
    fixes = build.local(here / "fixes.py").read_bytes()
    assert build.sha(common) == pins["before"] and build.sha(fixes) == index["fixes_sha256"]
    source = build.assemble(name, common.decode("utf-8-sig"), build.definitions(fixes.decode()))
    assert build.sha(source) == pins["after"]
    routines = [f for f in ast.parse(source).body
                if isinstance(f, ast.FunctionDef) and f.name in ("journal_row", "journal_patch")]
    assert len(routines) == 2
    scope = {}
    exec(compile(ast.Module(routines, []), name.as_posix(), "exec"), scope)
    repair = scope["journal_patch"]
    log = build.local(build.ROOT / name.parent / "events.jsonl")
    md = build.local(build.ROOT / "docs/experiments/journal.md")
    raw_log, raw_md = log.read_bytes(), md.read_bytes()
    expected = [scope["journal_row"](json.loads(row)) for row in raw_log.splitlines()]
    plain = raw_md.decode("utf-8-sig").splitlines()
    start, stop = "## Поэтапное обучение RL", "## Запуски новой серии"
    assert plain.count(start) == plain.count(stop) == 1
    section = plain[plain.index(start):plain.index(stop)+1]
    ids = [i for i, line in enumerate(section) if " | E-0095 | " in line]
    assert [section[i] for i in ids] == expected and len(set(expected)) == len(ids) == 1407

    def render(lines, eol="\n"):
        return (eol.join(lines) + eol).encode()

    def omit(numbers):
        removed = {ids[i-1] for i in numbers}
        return [s for i, s in enumerate(section) if i not in removed]

    original = render(section)
    assert repair(original, expected) == original
    for i in range(1, len(ids)+1):
        assert repair(render(omit([i])), expected) == original, i
    for missing in ([283, 284], range(4, 284), range(1, len(ids)+1)):
        assert repair(render(omit(missing), "\r\n"), expected) == render(section, "\r\n")
    moved = omit([283])
    moved.insert(moved.index(expected[283]), expected[282])
    assert [r for r in moved if " | E-0095 | " in r] == expected
    for invalid in (moved, section[:ids[0]] + ["manual edit"] + section[ids[0]:],
                    section[:ids[0]] + [expected[0]] + section[ids[0]:]):
        try:
            repair(render(invalid), expected)
        except ValueError:
            continue
        raise AssertionError("Corrupt journal accepted")
    assert md.read_bytes() == raw_md and log.read_bytes() == raw_log
    print("E-0095 OK: 1407 single omissions, 3 multiple omissions, 3 rejections. No files written.")


if __name__ == "__main__":
    main()
