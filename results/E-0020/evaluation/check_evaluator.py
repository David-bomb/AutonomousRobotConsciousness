"""Контроли заморозки и учёта на вымышленных служебных записях, без поездок."""
import ast
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as e


def rejects(action, exception=ValueError):
    try:
        action()
    except exception:
        return
    raise AssertionError("Ожидался отказ")


def test(root):
    for path in (HERE / "evaluate.py", HERE / "worker.py"):
        compile(path.read_bytes(), str(path), "exec")
    projection = ast.parse(e.OFFICIAL["policy.py"].read_bytes())
    view_class = next(n for n in projection.body if isinstance(n, ast.ClassDef) and n.name == "BlindView")
    expected = ["memory", "window", "position", "dx", "dy", "fuel_distance", "repair_distance", "last_move", "moved"]
    assert [n.target.id for n in view_class.body if isinstance(n, ast.AnnAssign)] == expected
    fields = [["F?"], ["###", "...", "#.#"], [0, 0], 3, 4, None, 0, None, False]
    echoed = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(b"NORTH\n"))
    prior_commands = {}
    view = SimpleNamespace(**dict(zip(expected, fields)), fuel=99, health=7)
    assert e.send_view(echoed, view, prior_commands) == "NORTH"
    assert json.loads(echoed.stdin.getvalue()) == fields
    echoed.stdout = BytesIO(b"WEST\n")
    view.fuel = 1
    rejects(lambda: e.send_view(echoed, view, prior_commands))
    print("OK: девять полей BlindView, скрытые ресурсы исключены, смена команды на том же входе обнаружена")

    source = root / "inbox/example"
    source.mkdir(parents=True)
    contents = {"policy_impl.py": b"from policy import BlindView\nfrom helper import marker\nraise RuntimeError('never import fixture')\n",
                "helper.py": b"marker = True\n", "weights.pt": b"fixture, not a model"}
    for rel, data in contents.items():
        (source / rel).write_bytes(data)
    spec = {"weights": "weights.pt", "files": {p: e.sha(b) for p, b in contents.items()},
            "manifest_sha256": "1" * 64, "validation_sha256": "2" * 64, "reviewer": "fixture",
            "contract_review": "fixture", "decision_rule": "fixture", "journal_run": "fixture"}
    e.write_new(source / "freeze.json", spec)
    with patch.object(e, "HERE", root), patch.object(e, "read_bank", side_effect=AssertionError("Доступ к картам")), redirect_stdout(StringIO()):
        e.register("example")
        rejects(lambda: e.register("example"))
        registered = root / "frozen/example"
        registration_bytes = (registered / "registered.json").read_bytes()
        registration = json.loads(registration_bytes)
        assert registration["imports"]["policy_impl.py"] == ["helper", "policy"]
        rejects(lambda: e.import_audit({"a.py": b"import subprocess\n"}))
        rejects(lambda: e.import_audit({"a.py": b"import ctypes\n"}))
        rejects(lambda: e.reviewed_dependencies({"native_libraries": {
            "fields.dll": {"source":"unregistered.cpp","symbols":["fields"],"review":"checked"}}}, {"fields.dll":"0"*64}))
        rejects(lambda: e.checked_child(source, "../weights.pt"))
        (source / "helper.py").write_bytes(b"changed")
        assert (registered / "bundle/helper.py").read_bytes() == contents["helper.py"]
        (registered / "bundle/helper.py").write_bytes(b"changed")
        rejects(lambda: e.run("example", "broken", e.sha(registration_bytes)))
        broken = root / "runs/broken"
        assert (broken / "failed.json").exists() and (broken / "started.json").exists()
        assert not (broken / "validation-access.json").exists()
        rejects(lambda: e.run("example", "broken", e.sha(registration_bytes)), FileExistsError)
        for name in ("run1", "run2"):
            directory = root / "runs" / name
            directory.mkdir()
            (directory / "registered.json").write_bytes(registration_bytes)
            rows = [{"index": n + 1, "name": f"fixture-{n}", "family": sorted(e.FAMILIES)[n % 10],
                     "status": "EMPTY", "success": 0, "steps": 1, "commands": ["WEST"]} for n in range(100)]
            data = b"".join(e.encode(row) for row in rows)
            (directory / "outcomes.jsonl").write_bytes(data)
            summary = {"maps": 100, "score": 0, "meets_85": False, "by_family": dict.fromkeys(e.FAMILIES, 0),
                       "registered_sha256": e.sha(registration_bytes), "outcomes_sha256": e.sha(data),
                       **{k: spec[k] for k in ("validation_sha256", "manifest_sha256")}}
            e.write_new(directory / "complete.json", summary)
        assert e.compare("run1", "run2") == 0
        rows[0]["commands"] = ["EAST"]
        changed = b"".join(e.encode(row) for row in rows)
        (directory / "outcomes.jsonl").write_bytes(changed)
        rejects(lambda: e.compare("run1", "run2"))
        summary["outcomes_sha256"] = e.sha(changed)
        (directory / "complete.json").write_bytes(e.encode(summary))
        assert e.compare("run1", "run2") == 1
    print("OK: регистрация без импорта политики, вложенный импорт, хеши, закрытый импорт, защита от замены")
    print("OK: начало и отказ сохранены, повторная запись с тем же ID отклонена до обращения к банку")
    print("OK: на вымышленных записях обнаружены повреждение хеша и одна изменённая команда при равном счёте")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        test(Path(temp))
