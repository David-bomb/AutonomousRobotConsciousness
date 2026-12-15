"""Оценка E-0020. Команды register и compare не читают банк валидации."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
DIPLOM = EXPERIMENT.parents[1]
BANK = EXPERIMENT / "split" / "validation-100.jsonl"
MANIFEST = EXPERIMENT / "split" / "manifest.json"
FAMILIES = set("rings estuaries chambers trees terraces mazes islands caverns hubs baffles".split())
OFFICIAL = {f"maze/{name}.py": DIPLOM / "maze" / f"{name}.py"
            for name in ("__init__", "interface", "grid", "memory", "levels", "environment")}
OFFICIAL["policy.py"] = DIPLOM / "results/E-0018/policy.py"
OFFICIAL["worker.py"] = HERE / "worker.py"
INFERENCE = {"device": "cpu", "seed": 0, "torch_threads": 1, "torch_interop_threads": 1,
             "deterministic_algorithms": True, "grad": False, "decision": "deterministic",
             "health_period": 2, "step_limit": "Environment default: 8 * height * width",
             "memory": "fresh Environment and policy process per map"}
LIBRARIES = {"torch", "numpy", "scipy"}
STANDARD = {"__future__", "collections", "dataclasses", "enum", "functools", "heapq",
            "itertools", "json", "math", "operator", "pathlib", "statistics",
            "struct", "types", "typing", "abc", "copy"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    check(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value) and
          not re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", value), "Недопустимый ID")
    return value


def hexdigest(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Нужен SHA-256 в нижнем регистре")
    return value


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def write_new(path, value):
    with path.open("xb") as file:
        file.write(encode(value))
        file.flush()
        os.fsync(file.fileno())


def read_json(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def versions():
    return {"python": sys.version, "platform": platform.platform(),
            **{name: importlib.metadata.version(name) for name in sorted(LIBRARIES)}}


def checked_child(base, rel):
    parts = rel.split("/")
    check(all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", p) and not p.endswith(".")
              and not re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", p, re.I)
              for p in parts), f"Недопустимое имя файла {rel}")
    path = base.joinpath(*parts)
    check(path.resolve() == path.absolute() and path.is_file(), f"Ожидался обычный файл {rel}")
    return path


def reviewed_dependencies(spec, files):
    native = spec.get("native_libraries", {})
    for lib, entry in native.items():
        check(lib.endswith((".dll", ".so", ".dylib")) and lib in files, "Нужна зарегистрированная библиотека")
        src = entry["source"]
        check(src in files and src.endswith((".c", ".cpp", ".cc", ".rs")), "Нужен проверенный исходник библиотеки")
        check(entry.get("review") and entry["symbols"] and all(re.fullmatch(r"[A-Za-z_]\w*", symbol)
              for symbol in entry["symbols"]), "Укажите аудит исходника, сборки и экспортов")
    extra = {}
    for name, entry in spec.get("extra_imports", {}).items():
        check(re.fullmatch(r"[A-Za-z_]\w*", name) and entry["review"], "Нужен аудит внешнего импорта")
        if name in sys.stdlib_module_names:
            check(entry["distribution"] == "stdlib", "Неверная привязка стандартного модуля")
            extra[name] = {"python": sys.version}
        else:
            dist = importlib.metadata.distribution(entry["distribution"])
            check(entry["distribution"] in importlib.metadata.packages_distributions().get(name, []),
                  "Модуль не предоставлен указанным дистрибутивом")
            index = dist.read_text("RECORD")
            check(index is not None and dist.version == entry["version"] and sha(index.encode()) ==
                  hexdigest(entry["record_sha256"]), "Версия или индекс файлов внешней зависимости изменились")
            extra[name] = {"distribution": entry["distribution"], "version": dist.version,
                           "record_sha256": entry["record_sha256"]}
    return extra


def import_audit(sources, extra=(), native=()):
    local = {p.split("/")[0].removesuffix(".py") for p in sources if p.endswith(".py")}
    reserved = LIBRARIES | set(sys.stdlib_module_names) | {"maze", "policy", "worker"}
    check(not (local & reserved), f"Конфликт имён модулей: {local & reserved}")
    result = {}
    for path in sorted(p for p in sources if p.endswith(".py")):
        names = set()
        for node in ast.walk(ast.parse(sources[path], filename=path)):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add("." * node.level + (node.module or ""))
                if node.level == 0 and node.module in {"maze", "policy"}:
                    allowed = {"interface", "grid"} if node.module == "maze" else {
                        "BlindView", "Fields", "MOVES", "OFFSETS", "edges"}
                    check(all(a.name in allowed for a in node.names), f"Проверить импорт {path}:{node.lineno}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                check(node.func.id not in {"__import__", "eval", "exec", "compile"},
                      f"Динамический код {path}:{node.lineno}")
                if node.func.id == "import_module":
                    check(node.args and isinstance(node.args[0], ast.Constant) and
                          isinstance(node.args[0].value, str), f"Не указан точный импорт {path}:{node.lineno}")
                    names.add(node.args[0].value)
        for name in names:
            if name.startswith("."):
                check("/" in path, f"Относительный импорт вне подпакета {path}")
                continue
            root = name.split(".")[0]
            check(root in local | STANDARD | LIBRARIES | set(extra) or (root == "ctypes" and native)
                  or name in {"sys", "importlib", "policy", "maze", "maze.interface", "maze.grid", "results.E-0018.policy"},
                  f"Неаудированный импорт {name} в {path}")
        result[path] = sorted(names)
    return result


def register(candidate):
    inbox = HERE / "inbox" / candidate
    spec = read_json(checked_child(inbox, "freeze.json"))
    files = spec["files"]
    weights = spec["weights"]
    check("policy_impl.py" in files and weights in files and weights != "policy_impl.py", "Нужны код и веса")
    check(not weights.endswith(".py"), "Код и веса должны быть отдельными файлами")
    for key in ("reviewer", "contract_review", "decision_rule", "journal_run"):
        check(isinstance(spec.get(key), str) and spec[key].strip(), f"Не заполнено {key}")
    for key in ("manifest_sha256", "validation_sha256"):
        hexdigest(spec[key])
    check(len({p.casefold() for p in files}) == len(files), "Повтор имени файла")
    sources = {}
    extra = reviewed_dependencies(spec, files)
    native = spec.get("native_libraries", {})
    reviewed_native = set(native) | {entry["source"] for entry in native.values()}
    for rel, expected in files.items():
        check(rel == weights or rel in reviewed_native or
              rel.endswith((".py", ".json", ".npz", ".npy", ".pt", ".pth", ".safetensors")),
              f"Недопустимый тип вложения {rel}")
        data = checked_child(inbox, rel).read_bytes()
        check(sha(data) == hexdigest(expected), f"Хеш не совпал: {rel}")
        sources[rel] = data
    registry = HERE / "frozen"
    registry.mkdir(exist_ok=True)
    destination = registry / candidate
    check(not destination.exists(), "Кандидат уже зарегистрирован")
    imports = import_audit(sources, extra, native)
    runtime = {name: path.read_bytes() for name, path in OFFICIAL.items()}
    with tempfile.TemporaryDirectory(dir=registry) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        for area, contents in [("bundle", sources), ("runtime", runtime)]:
            for name, data in contents.items():
                target = stage / area / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        record = {"candidate": candidate, "registered": now(), "spec": spec, "imports": imports,
                  "runtime": {p: sha(b) for p, b in runtime.items()}, "versions": versions(), "extra_imports": extra,
                  "inference": INFERENCE, "evaluator_sha256": sha(Path(__file__).read_bytes())}
        write_new(stage / "registered.json", record)
        stage.rename(destination)
    print(sha((destination / "registered.json").read_bytes()))


def copy_checked_snapshot(frozen, dest, record):
    for area, files in [("bundle", record["spec"]["files"]), ("runtime", record["runtime"])]:
        for rel, expected in files.items():
            data = checked_child(frozen / area, rel).read_bytes()
            check(sha(data) == expected, f"Изменён зафиксированный файл {rel}")
            path = dest / area / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                file.write(data)


def read_bank(spec):
    # Только эти два фиксированных пути; хешируется тот же буфер, который разбирается.
    for path in (BANK, MANIFEST):
        check(path.resolve() == path.absolute(), "Ссылка вместо фиксированного файла валидации")
    manifest = MANIFEST.read_bytes()
    check(sha(manifest) == spec["manifest_sha256"], "Подмена манифеста валидации")
    manifest_data = json.loads(manifest)
    check(manifest_data["run"] == "E-0020/V00" and manifest_data["validation"] == BANK.name and
          manifest_data["sha256"] == spec["validation_sha256"] and manifest_data["maps"] == 100
          and manifest_data["clean"] is True and manifest_data["native_witness_success"] == 100,
          "Манифест V00 не подтверждает зафиксированную валидационную сотню")
    data = BANK.read_bytes()
    check(sha(data) == spec["validation_sha256"], "Подмена validation-100")
    rows = [json.loads(line) for line in data.splitlines()]
    check(len(rows) == 100 and len({r["name"] for r in rows}) == 100, "Нужны 100 различных карт")
    check(Counter(r["family"] for r in rows) == {f: 10 for f in FAMILIES}, "Неверная разбивка семейств")
    return rows


def send_view(process, view, prior_commands):
    fields = [view.memory, view.window, view.position, view.dx, view.dy, view.fuel_distance,
              view.repair_distance, view.last_move.name if view.last_move else None, view.moved]
    payload = encode(fields)
    process.stdin.write(payload)
    process.stdin.flush()
    line = process.stdout.readline(128)
    check(line.endswith(b"\n"), "Политика прервала вывод или вернула повреждённую команду")
    name = line.decode("ascii").strip()
    previous = prior_commands.setdefault(hashlib.sha256(payload).digest(), name)
    check(name == previous, "Одинаковый BlindView получил разные физические команды")
    return name


def play(row, index, directory, snapshot, spec, prior_commands):
    from maze.environment import Environment, Status
    from maze.interface import Move
    from maze.levels import Level
    from policy import BlindView

    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    env = Environment(level)
    commands = []
    stem = f"map-{index:03d}"
    native = {lib: {"symbols": entry["symbols"], "sha256": spec["files"][lib]}
              for lib, entry in spec.get("native_libraries", {}).items()}
    command = [sys.executable, "-I", "-B", str(snapshot / "runtime/worker.py"), spec["weights"], json.dumps(native)]
    settings = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1"}
    with (directory / (stem + ".jsonl")).open("xb") as trace, (directory / (stem + ".stderr")).open("xb") as err:
        trace.write(encode({"index": index, "family": row["family"], "name": row["name"], "started": now()}))
        trace.flush()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                              cwd=snapshot / "bundle", env=settings) as process:
            try:
                while env.status == Status.RUNNING:
                    name = send_view(process, BlindView.observe(env.view), prior_commands)
                    move = Move[name]
                    env.step(move)
                    trace.write(encode(name))
                    trace.flush()
                    commands.append(name)
                process.stdin.close()
                check(process.wait() == 0, "Ошибка процесса политики")
            finally:
                if process.poll() is None:
                    process.kill()
    return {"index": index, "family": row["family"], "name": row["name"], "status": env.status.name,
            "steps": env.steps, "limit": env.limit, "success": int(env.status == Status.SUCCESS),
            "commands": commands}


def run(candidate, run_id, registration_hash):
    check(sys.flags.isolated and sys.dont_write_bytecode, "Запускать Python с -I -B")
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    directory = runs / run_id
    directory.mkdir()  # ID занят до любых проверок и до открытия split.
    write_new(directory / "started.json", {"run": run_id, "candidate": candidate, "utc": now(),
                                          "registration_sha256": registration_hash})
    try:
        frozen = HERE / "frozen" / candidate
        data = checked_child(frozen, "registered.json").read_bytes()
        check(sha(data) == registration_hash, "Укажите хеш из предварительной регистрации")
        record = json.loads(data)
        check(record.get("extra_imports", {}) == reviewed_dependencies(record["spec"], record["spec"]["files"]),
              "Аудированные зависимости изменились")
        check(record["candidate"] == candidate and record["versions"] == versions() and
              record["inference"] == INFERENCE and record["evaluator_sha256"] == sha(Path(__file__).read_bytes()),
              "Регистрация не соответствует кандидату, версиям или оценщику")
        snapshot = directory / "snapshot"
        copy_checked_snapshot(frozen, snapshot, record)
        write_new(directory / "registered.json", record)
        sys.path.insert(0, str(snapshot / "runtime"))
        spec = record["spec"]
        write_new(directory / "validation-access.json", {"utc": now(), "manifest_sha256": spec["manifest_sha256"],
                                                        "validation_sha256": spec["validation_sha256"]})
        rows = read_bank(spec)
        counts = Counter({family: 0 for family in FAMILIES})
        prior_commands = {}
        steps = 0
        with (directory / "outcomes.jsonl").open("xb") as file:
            for index, row in enumerate(rows, 1):
                outcome = play(row, index, directory, snapshot, spec, prior_commands)
                file.write(encode(outcome))
                file.flush()
                os.fsync(file.fileno())
                counts[row["family"]] += outcome["success"]
                steps += outcome["steps"]
        total = sum(counts.values())
        summary = {"run": run_id, "candidate": candidate, "registered_sha256": registration_hash,
                   "validation_sha256": spec["validation_sha256"], "manifest_sha256": spec["manifest_sha256"],
                   "maps": 100, "score": total, "by_family": counts, "meets_85": total >= 85,
                   "distinct_blind_views": len(prior_commands), "repeated_view_checks": steps - len(prior_commands),
                   "outcomes_sha256": sha((directory / "outcomes.jsonl").read_bytes()), "finished": now()}
        write_new(directory / "complete.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
    except BaseException as error:
        write_new(directory / "failed.json", {"utc": now(), "error": repr(error)})
        raise


def compare(left, right):
    check(left != right, "Для независимого повтора нужны два запуска")
    outcomes = []
    registrations = []
    for name in (left, right):
        directory = HERE / "runs" / name
        summary = read_json(directory / "complete.json")
        data = (directory / "outcomes.jsonl").read_bytes()
        check(sha(data) == summary["outcomes_sha256"], "Хеш исходов изменён")
        registration = (directory / "registered.json").read_bytes()
        check(sha(registration) == summary["registered_sha256"], "Регистрация результата изменилась")
        spec = json.loads(registration)["spec"]
        check(all(summary[k] == spec[k] for k in ("validation_sha256", "manifest_sha256")), "Изменена привязка банка")
        registrations.append(summary["registered_sha256"])
        rows = [json.loads(line) for line in data.splitlines()]
        check(len(rows) == 100 and len({r["name"] for r in rows}) == 100, "Неполный прогон")
        check(Counter(r["family"] for r in rows) == {f: 10 for f in FAMILIES}, "Изменены семейства")
        counts = Counter({family: 0 for family in FAMILIES})
        for index, row in enumerate(rows, 1):
            check(row["index"] == index and row["steps"] == len(row["commands"]) and
                  row["status"] in {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"} and
                  row["success"] == int(row["status"] == "SUCCESS"), "Некорректный исход")
            counts[row["family"]] += row["success"]
        score = sum(counts.values())
        check(summary["by_family"] == dict(counts) and summary["maps"] == 100 and summary["score"] == score
              and summary["meets_85"] == (score >= 85), "Сводка не совпадает с исходами")
        outcomes.append(rows)
    check(registrations[0] == registrations[1], "Разная заморозка")
    different = [a["index"] for a, b in zip(*outcomes) if a != b]
    print(json.dumps({"maps": 100, "different_indices": different, "identical": not different}))
    return int(bool(different))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("candidate", type=identifier)
    evaluate = sub.add_parser("run")
    evaluate.add_argument("candidate", type=identifier)
    evaluate.add_argument("run_id", type=identifier)
    evaluate.add_argument("registration_sha256", type=hexdigest)
    cmp = sub.add_parser("compare")
    cmp.add_argument("first", type=identifier)
    cmp.add_argument("second", type=identifier)
    args = parser.parse_args()
    if args.action == "register":
        register(args.candidate)
    elif args.action == "run":
        run(args.candidate, args.run_id, args.registration_sha256)
    else:
        return compare(args.first, args.second)
    return 0


if __name__ == "__main__":
    sys.exit(main())
