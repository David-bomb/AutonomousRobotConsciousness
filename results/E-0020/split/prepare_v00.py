"""Подготовить V00 по карточке E-0020. Повторный запуск требует нового пустого каталога."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
import json
from pathlib import Path
import random
import sys


OUT = Path(__file__).resolve().parent
DIPLOM = OUT.parents[2]
E18 = DIPLOM / "results/E-0018"
LAB = Path("C:/Users/David/pers_projects/Codex_research_lab")
EARLIER = LAB / "projects/blind-navigation-prep/work/holdout/attempt-1"
INITIAL_SEED = 20361203


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def jsonl_bytes(records):
    return b"".join((json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
                    for item in records)


def write(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_shape(shape):
    # Асимметричная прямоугольная фигура. Эталон не содержит меток.
    original = ["A#..#", ".F.RB", "##.##"]
    binary = [s.translate(str.maketrans("ABFR", "....")) for s in original]
    reference = shape(binary)
    count = 0
    for symbols in permutations("ABFR"):
        data = [s.translate(str.maketrans("ABFR", "".join(symbols))) for s in original]
        for _ in range(4):
            for reflected in (data, [s[::-1] for s in data]):
                outer = "#" * (len(reflected[0]) + 3)
                padded = [outer, outer, *["#" + s + "##" for s in reflected], outer]
                check(shape(reflected) == shape(padded) == reference, "Сбой канонизации")
                count += 2
            data = ["".join(col) for col in zip(*data[::-1])]
    check(shape(["A...#", ".F.RB", "##.##"]) != reference, "Потеря изменения дороги")
    return {"equivalent_variants": count, "different_road_count_distinguished": True}


def build_batch(generator, seed):
    maps, certificates, seen = [], {}, set()
    rejections = []
    for fi, family in enumerate(generator.FAMILIES):
        for i in range(10):
            # Правила исходного generate.main для split=dev и десяти карт на семейство.
            nf = (i + 3 * fi) % 10
            nr = (3 * nf + fi + 1) % 10
            material = f"{seed}/dev/{family}/{i}".encode()
            local_seed = int.from_bytes(sha256(material).digest()[:8], "big")
            rng = random.Random(local_seed)
            name = f"e20-v00-validation-{family}-{i + 1:03}"
            for attempt in range(1000):
                try:
                    case, route, _, wall_hash, _ = generator.build(family, nf, nr, rng, seen)
                    break
                except generator.Retry as exc:
                    rejections.append(dict(name=name, seed=local_seed, attempt=attempt + 1, reason=str(exc)))
            else:
                raise RuntimeError("Исчерпан лимит кандидатов исходного генератора")
            seen.add(wall_hash)
            maps.append(dict(name=name, family=family, **case))
            certificates[name] = dict(seed=local_seed, path=route, original_name=f"e18-dev-{family}-{i + 1:03}")
    random.Random(f"{seed}/dev/order").shuffle(maps)
    return maps, certificates, rejections


def reference_shapes(auditor, path, expected_hash, count):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected_hash, "Изменились байты " + str(path))
    keys = [auditor.shape(grid) for _, _, grid in auditor.records(raw, path)]
    check(len(keys) == len(set(keys)) == count, "Изменился состав " + str(path))
    return set(keys)


def replay(maps, certificates):
    # Вызов только для одобренной по отпечаткам новой партии. Файловые банки в API не передаются.
    sys.path.insert(0, str(DIPLOM))
    from maze.environment import Environment, Status
    from maze.interface import Move
    from maze.levels import Level

    results = []
    for row in maps:
        case = certificates[row["name"]]
        route = case["path"]
        level = Level.parse("\n".join([row["name"], f"{row['fuel']} {row['health']}", *row["grid"]]))
        env = Environment(level)
        check(route[0] == level.start and route[-1] == level.goal, "Концы маршрута")
        for a, b in zip(route, route[1:]):
            env.step(Move((b[0] - a[0], b[1] - a[1])))
            check(env.moved and env.position == b, "Штатная среда отклонила ход свидетеля")
        check(env.status == Status.SUCCESS and env.steps == len(route) - 1, "Ошибка свидетеля")
        results.append(dict(name=row["name"], **case, status=env.status.name, steps=env.steps))
    return results


def main():
    check(not (OUT / "manifest.json").exists(), "V00 уже зафиксирована")
    rule = EARLIER / "preregistration.json"
    prior = EARLIER / "manifest.json"
    check(digest(rule) == "b115eebdb381fc576f00650f50bb14bed0b8b9877c83d7f60656404653f0c5e7", "Версия E-0019")
    check(digest(prior) == "fe011126639827a8ca7a84828a833f4809cb30168de690c87276e6462e92a0fb", "Манифест E-0019")
    pinned = json.loads(rule.read_bytes())["source_sha256_relative_to_diplom"]
    for relative, expected in pinned.items():
        check(digest(DIPLOM / relative) == expected, "Изменился источник " + relative)
    generator = load_module("e18_gen", E18 / "data/generate.py")
    auditor = load_module("e18_audit", E18 / "audit/audit_splits.py")
    controls = verify_shape(auditor.shape)
    baseline = json.loads((E18 / "audit/split_audit.json").read_bytes())["sources"]
    prior_manifest = json.loads(prior.read_bytes())
    old_dev_keys = reference_shapes(auditor, E18 / "data/dev.jsonl", baseline["dev"]["sha256"], 100)
    old_holdout_keys = reference_shapes(auditor, Path(prior_manifest["evaluator_locator"]),
                                        prior_manifest["holdout_sha256"], 100)
    seed = INITIAL_SEED
    while True:
        batch = OUT / "custodian" / f"seed-{seed}"
        batch.mkdir(parents=True)
        maps, certificates, rejections = build_batch(generator, seed)
        candidate = batch / "candidate.jsonl"
        write(candidate, jsonl_bytes(maps))
        write(batch / "generator-retries.jsonl", jsonl_bytes(rejections))
        write(batch / "certificates.json", json_bytes(certificates))
        families = Counter(m["family"] for m in maps)
        check(len(maps) == len(certificates) == len({m["name"] for m in maps}) == 100 and
              families == {family: 10 for family in generator.FAMILIES}, "Состав партии")
        keys = {auditor.shape(row["grid"]) for row in maps}
        report = auditor.audit(E18 / "data/train.jsonl", candidate, DIPLOM)
        check(report["sources"]["train"]["records"] == 500, "Число train")
        for name, old in baseline.items():
            if name != "dev":
                for field in ("records", "sha256", "unique_shapes", "files_sha256"):
                    check(report["sources"][name].get(field) == old.get(field), "Расхождение " + name)
        check(all("dev" in row["new"] for row in report["overlaps"]), "Пересечение внутри старых банков")
        write(batch / "geometry-audit.json", json_bytes(report))
        intersections = Counter()
        for row in report["overlaps"]:
            if "train" in row["new"]:
                intersections["e18_train"] += 1
            intersections.update(row["references"])
        banks = {name: {"records": info["records"], "sha256": info["sha256"],
                        "overlap": intersections[name]}
                 for name, info in baseline.items() if name not in ("train", "dev")}
        banks.update({
            "e18_train": {"records": 500, "sha256": baseline["train"]["sha256"], "overlap": intersections["e18_train"]},
            "e18_dev": {"records": 100, "sha256": baseline["dev"]["sha256"], "overlap": len(keys & old_dev_keys)},
            "e19_holdout": {"records": 100, "sha256": prior_manifest["holdout_sha256"], "overlap": len(keys & old_holdout_keys)},
        })
        duplicates = len(maps) - len(keys)
        clean = not duplicates and all(bank["overlap"] == 0 for bank in banks.values())
        write(batch / "gate.json", json_bytes(dict(clean=clean, internal=duplicates, banks=banks)))
        if clean:
            break
        seed += 1

    results = replay(maps, certificates)
    write(batch / "witness-results.jsonl", jsonl_bytes(results))
    fixed = OUT / "validation-100.jsonl"
    fingerprints = OUT / "validation-fingerprints.txt"
    write(fixed, candidate.read_bytes())
    write(fingerprints, ("\n".join(sorted(keys)) + "\n").encode("ascii"))
    check(digest(fixed) == digest(candidate), "Байты зафиксированного корпуса изменились")
    geometry_audit = {
        "run": "V00", "clean": clean, "within_validation_duplicates": duplicates, "banks": banks,
        "canonicalization": report["geometry"], "positive_and_negative_controls": controls,
        "limits": "Для шести прежних банков без сеток сверены опубликованные D4-отпечатки с нормализованной "
                  "рамкой исходного E-0018. Проверка касается точных совпадений геометрии.",
        "rejected_batches": seed - INITIAL_SEED,
        "native_witnesses": len(results), "witness_success": sum(r["status"] == "SUCCESS" for r in results),
        "previous_bank_rollouts": 0, "policy_rollouts": 0,
    }
    audit_file = OUT / "audit.json"
    write(audit_file, json_bytes(geometry_audit))
    manifest = {
        "run": "E-0020/V00", "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "first_seed": INITIAL_SEED, "collision_rule": "Отклонить всю партию и увеличить seed на 1.",
        "validation": fixed.name, "sha256": digest(fixed), "maps": len(maps),
        "families": families, "initial_conditions": "Поля grid, fuel, health каждой строки validation-100.jsonl.",
        "audit": audit_file.name, "audit_sha256": digest(audit_file), "clean": clean,
        "compared_banks": len(banks), "native_witness_success": len(results),
        "fingerprints": fingerprints.name, "fingerprints_sha256": digest(fingerprints),
        "fingerprint_function": "results/E-0018/audit/audit_splits.py:shape", "fingerprint_format": "sorted ASCII SHA-256, LF, one per line",
        "use": "Хранитель сверяет новые train по отпечаткам. Только независимый проверяющий читает карты "
               "для оценки после регистрации хешей кода, весов, параметров вывода и валидационной сотни.",
        "method": "Исходный E-0018 BUILDERS и build; dev=10, train=0. Перед нативным replay "
                  "фильтр всей партии по отпечаткам. На проверенных новых картах один маршрут-свидетель на карту.",
        "v00_script_sha256": digest(Path(__file__)), "sources_sha256": pinned,
        "private_witness_results_sha256": digest(batch / "witness-results.jsonl"),
    }
    write(OUT / "manifest.json", json_bytes(manifest))
    print(json.dumps({k: manifest[k] for k in ("sha256", "maps", "clean", "compared_banks", "native_witness_success")}))


if __name__ == "__main__":
    main()
