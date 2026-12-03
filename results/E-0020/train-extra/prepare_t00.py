"""Подготовить train T00; для воспроизведения передать новый выходной каталог."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys


HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / "split"
DIPLOM = HERE.parents[2]
E18 = DIPLOM / "results/E-0018"
V00_MANIFEST = "d051b4d2649b498bd6659f4e3904a167e5bc9f6d950faa9d09540e3293a5d0fa"
SEED = 20361204


def pinned_read(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Изменилась SHA-256 {path}")
    return raw


def load_references(v00, auditor, validation, proof):
    old = json.loads((E18 / "audit/split_audit.json").read_bytes())["sources"]
    banks = {}

    def register(name, keys):
        fingerprints = list(keys)
        expected = proof["banks"][name]["records"] if name in proof["banks"] else validation["maps"]
        v00.check(len(fingerprints) == expected and
                  all(re.fullmatch(r"[a-f0-9]{64}", k) for k in fingerprints), "Состав банка " + name)
        banks[name] = set(fingerprints)

    files = {name: DIPLOM / rel for name, (rel, _) in auditor.MAP_BANKS.items()}
    files.update(e18_train=E18 / "data/train.jsonl", e18_dev=E18 / "data/dev.jsonl",
                 e19_holdout=DIPLOM / "results/E-0019/holdout/e19-holdout-v1.jsonl")
    for name, path in files.items():
        raw = pinned_read(path, proof["banks"][name]["sha256"])
        register(name, (auditor.shape(grid) for _, _, grid in auditor.records(raw, path)))
    catalog = old["catalog"]
    catalog_manifest = json.loads(pinned_read(DIPLOM / catalog["manifest"], catalog["sha256"]))
    levels = sorted((DIPLOM / "maze/levels").glob("*.txt"))
    v00.check(set(catalog_manifest) == {p.stem for p in levels}, "Изменился каталог уровней")
    register("catalog", (auditor.shape(pinned_read(p, catalog["files_sha256"][p.name])
                                        .decode("utf-8-sig").splitlines()[2:]) for p in levels))
    for name, (relative, _) in auditor.HASH_BANKS.items():
        archived = json.loads(pinned_read(DIPLOM / relative, proof["banks"][name]["sha256"]))
        if isinstance(archived, list):
            hashes = [item["geometry"] for item in archived]
        elif name == "E0004":
            hashes = archived["splits"]["holdout"].values()
        else:
            hashes = archived["geometries"].values()
        register(name, hashes)
    v00.check(set(banks) == set(proof["banks"]), "Список источников отличается от V00")
    index = pinned_read(SPLIT / validation["fingerprints"], validation["fingerprints_sha256"])
    register("e20_validation", index.decode("ascii").splitlines())
    v00.check(len(banks["e20_validation"]) == 100, "Неуникальные отпечатки validation")
    return banks


def sample(generator, auditor, banks):
    excluded = set.union(*banks.values())
    maps, witnesses, retries, seen = [], {}, [], {}
    for fi, family in enumerate(generator.FAMILIES):
        for i in range(300):
            name = f"e20-t00-train-{family}-{i + 1:03}"
            # Точные формулы для train исходного генератора E-0018.
            nf = (i + 3 * fi + i // 10) % 10
            nr = (3 * nf + fi + 3 * (i // 10)) % 10
            local = int.from_bytes(sha256(f"{SEED}/train/{family}/{i}".encode()).digest()[:8], "big")
            rng = random.Random(local)
            for attempt in range(1, 1001):
                try:
                    # Отдельный D4-фильтр ниже регистрирует точный отпечаток каждого повтора.
                    row, path, _, _, _ = generator.build(family, nf, nr, rng, frozenset())
                except generator.Retry as exc:
                    retries.append(dict(name=name, seed=local, attempt=attempt, reason=str(exc)))
                    continue
                key = auditor.shape(row["grid"])
                if key in seen or key in excluded:
                    retries.append(dict(name=name, seed=local, attempt=attempt, reason="D4 collision",
                                        fingerprint=key, earlier_slot=seen.get(key),
                                        banks=sorted(bank for bank, keys in banks.items() if key in keys)))
                    continue
                seen[key] = name
                maps.append(dict(name=name, family=family, **row))
                witnesses[name] = dict(seed=local, attempt=attempt, path=path)
                break
            else:
                raise RuntimeError("Превышен лимит 1000 попыток для " + name)
    random.Random(f"{SEED}/train/order").shuffle(maps)
    return maps, witnesses, retries


def prepare(out):
    # Повторный запуск в готовой партии запрещён до импорта симулятора или генерации.
    out.mkdir(parents=True, exist_ok=True)
    private = out / "custodian"
    private.mkdir()
    validation = json.loads(pinned_read(SPLIT / "manifest.json", V00_MANIFEST))
    pinned_read(SPLIT / "prepare_v00.py", validation["v00_script_sha256"])
    sys.path.insert(0, str(SPLIT))
    import prepare_v00 as v00

    sources = validation["sources_sha256"]
    for relative, expected in sources.items():
        pinned_read(DIPLOM / relative, expected)
    auditor = v00.load_module("geometry", E18 / "audit/audit_splits.py")
    generator = v00.load_module("maps", E18 / "data/generate.py")
    proof = json.loads(pinned_read(SPLIT / validation["audit"], validation["audit_sha256"]))
    banks = load_references(v00, auditor, validation, proof)
    controls = v00.verify_shape(auditor.shape)
    maps, witnesses, retries = sample(generator, auditor, banks)
    v00.write(private / "rejections.jsonl", v00.jsonl_bytes(retries))
    staged = private / "candidate.jsonl"
    v00.write(staged, v00.jsonl_bytes(maps))
    # Полная проверка заново, по сохранённым байтам, до допуска в Environment.
    saved = [json.loads(line) for line in staged.read_bytes().splitlines()]
    ids = {row["name"] for row in saved}
    fingerprints = {auditor.shape(row["grid"]) for row in saved}
    families = Counter(row["family"] for row in saved)
    pairs = Counter(("".join(row["grid"]).count("F"), "".join(row["grid"]).count("R")) for row in saved)
    v00.check(len(saved) == len(ids) == len(witnesses) == len(fingerprints) == 3000 and
              ids == set(witnesses) and families == {family: 300 for family in generator.FAMILIES} and
              pairs == {(f, r): 30 for f in range(10) for r in range(10)}, "Квоты, геометрии или ID")
    overlaps = {bank: len(fingerprints & keys) for bank, keys in banks.items()}
    v00.check(all(n == 0 for n in overlaps.values()), "Обнаружена запрещённая геометрия")
    # Базовый аудит E-0018 с собственной реализацией обхода прежних банков.
    independent = auditor.audit(E18 / "data/train.jsonl", staged, DIPLOM)
    v00.check(independent["clean"] and independent["sources"]["dev"]["unique_shapes"] == 3000,
              "Аудит E-0018 отклонил партию")
    v00.write(out / "train-fingerprints.txt", ("\n".join(sorted(fingerprints)) + "\n").encode("ascii"))
    references = {bank: {"records": entry["records"], "sha256": entry["sha256"]}
                  for bank, entry in proof["banks"].items()}
    references["e20_validation"] = {"records": validation["maps"], "sha256": validation["sha256"],
                                    "fingerprints_sha256": validation["fingerprints_sha256"]}
    gate = dict(admitted=3000, seed=SEED, split="train", candidate_sha256=v00.digest(staged),
                algorithm=independent["geometry"], controls=controls, references=references,
                reference_rows=sum(entry["records"] for entry in references.values()),
                unique_reference_shapes=len(set.union(*banks.values())), overlaps=overlaps,
                internal_duplicates=len(saved) - len(fingerprints),
                retries_by_reason=Counter(row["reason"] for row in retries),
                collision_exclusions=sum(row["reason"] == "D4 collision" for row in retries))
    v00.write(out / "geometry-audit.json", v00.json_bytes(gate))
    print("Geometry gate passed: 3000 / 3000", flush=True)
    results = v00.replay(saved, witnesses)
    v00.check(len(results) == 3000 and all(r["status"] == "SUCCESS" for r in results), "Свидетели")
    v00.write(private / "witnesses.jsonl", v00.jsonl_bytes(results))
    fixed = out / "train.jsonl"
    v00.check(not fixed.exists() and v00.digest(staged) == gate["candidate_sha256"], "Байты партии")
    staged.rename(fixed)
    artifacts = [fixed, out / "train-fingerprints.txt", out / "geometry-audit.json",
                 private / "witnesses.jsonl", private / "rejections.jsonl"]
    manifest = dict(run="E-0020/T00", utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
                    split="train", train="train.jsonl", sha256=v00.digest(fixed), maps=len(saved),
                    families=families, station_pairs=len(pairs), maps_per_station_pair=30,
                    witness_success=len(results), previous_bank_rollouts=0, policy_rollouts=0,
                    compared_banks=len(banks), reference_records=gate["reference_rows"], overlap=0,
                    internal_duplicates=0, collision_exclusions=gate["collision_exclusions"],
                    generator_retry_total=len(retries) - gate["collision_exclusions"],
                    procedure_sha256=v00.digest(Path(__file__)), python=sys.version, sources_sha256=sources,
                    v00_manifest_sha256=V00_MANIFEST, v00_replay_module_sha256=validation["v00_script_sha256"],
                    artifacts_sha256={p.relative_to(out).as_posix(): v00.digest(p) for p in artifacts},
                    reproduce="python -B prepare_t00.py <новый каталог>. Для слота i с нулевой нумерацией "
                              "используется исходный поток SHA-256(seed/train/family/i). При каждом отказе "
                              "тот же RNG продолжается для того же слота. После общего допуска воспроизводятся "
                              "только штатные свидетели T00. Validation-100 читается исключительно по индексу отпечатков.")
    v00.write(out / "manifest.json", v00.json_bytes(manifest))
    print(json.dumps({key: manifest[key] for key in ("sha256", "maps", "witness_success", "collision_exclusions")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE)
    prepare(parser.parse_args().out.resolve())
