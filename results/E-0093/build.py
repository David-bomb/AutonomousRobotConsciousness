"""Build the registered E-0093 training dataset. No evaluation-bank simulation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E18 = ROOT / "results/E-0018"
E20 = ROOT / "results/E-0020"
T02 = E20 / "train-t02"
sys.path.insert(0, str(E20 / "split"))
import prepare_v00 as v00


SEED = 20361207


def pinned(path, digest):
    data = path.read_bytes()
    v00.check(sha256(data).hexdigest() == digest, f"Source hash mismatch: {path}")
    return data


def references():
    audit = json.loads(pinned(T02 / "geometry-audit.json",
                              "9069c708e8eae7abce2dcac62852aac30f0a1134e93baecbecaa0b2cb2329c8f"))
    banks = {}
    for relative, digest in audit["source_sha256"].items():
        if relative.startswith("custodian/index/"):
            banks[Path(relative).stem] = set(pinned(T02 / relative, digest).decode("ascii").splitlines())
    extra = pinned(T02 / "train-fingerprints.txt",
                   "0af3cebf81a86c14572c271f1855c85e64fc75adfee29f67eb1c9910c1115f1c")
    banks["e20_t02"] = set(extra.decode("ascii").splitlines())
    v00.check(len(banks) == 22 and len(banks["e20_t02"]) == 12000, "Incomplete reference index")
    return banks


def generate(generator, shape, excluded):
    maps, routes, rejected = [], {}, []
    seen = set()
    for fi, family in enumerate(generator.FAMILIES):
        for slot in range(50, 100):
            name = f"e93-train-{family}-{slot+1:03d}"
            seed = int.from_bytes(sha256(f"{SEED}/train/{family}/{slot}".encode()).digest()[:8], "big")
            rng = random.Random(seed)
            fuel_sites = (slot + 3*fi + slot//10) % 10
            repair_sites = (3*fuel_sites + fi + 3*(slot//10)) % 10
            for attempt in range(1, 1001):
                try:
                    row, path, *_ = generator.build(family, fuel_sites, repair_sites, rng, frozenset())
                except generator.Retry as exc:
                    rejected.append(dict(name=name, attempt=attempt, reason=str(exc)))
                    continue
                key = shape(row["grid"])
                if key in excluded or key in seen:
                    rejected.append(dict(name=name, attempt=attempt, reason="geometry collision", sha256=key))
                    continue
                seen.add(key)
                maps.append(dict(name=name, family=family, **row))
                routes[name] = dict(seed=seed, attempt=attempt, path=path)
                break
            else:
                raise RuntimeError(f"No map for {name}")
    random.Random(f"{SEED}/train/order").shuffle(maps)
    return maps, routes, rejected


def build():
    dest = HERE / "data"
    if dest.exists():
        raise FileExistsError(dest)
    validation = json.loads(pinned(E20 / "split/manifest.json",
                                   "d051b4d2649b498bd6659f4e3904a167e5bc9f6d950faa9d09540e3293a5d0fa"))
    for relative, digest in validation["sources_sha256"].items():
        pinned(ROOT / relative, digest)
    banks = references()
    generator = v00.load_module("e18_generator", E18 / "data/generate.py")
    shape = v00.load_module("e18_audit", E18 / "audit/audit_splits.py").shape
    base_bytes = (E18 / "data/train.jsonl").read_bytes()
    base = list(map(json.loads, base_bytes.splitlines()))
    base_keys = {shape(row["grid"]) for row in base}
    v00.check(len(base_keys) == len(base) == 500 and base_keys == banks["e18_train"], "Base train differs")
    new, routes, retries = generate(generator, shape, set.union(*banks.values()))
    train = base + new
    keys = {shape(row["grid"]) for row in train}
    overlaps = {name: len(keys & index) for name, index in banks.items()}
    v00.check(all(n == (500 if name == "e18_train" else 0) for name, n in overlaps.items()), "Overlap")
    families = Counter(row["family"] for row in train)
    pairs = Counter((g.count("F"), g.count("R")) for g in ("".join(row["grid"]) for row in train))
    v00.check(families == dict.fromkeys(generator.FAMILIES, 100) and
              pairs == {(f, r): 10 for f in range(10) for r in range(10)}, "Unbalanced cohort")
    v00.check(len(train) == len(keys) == len({r["name"] for r in train}) == 1000, "Duplicate geometry or ID")
    witnesses = v00.replay(new, routes)
    with TemporaryDirectory(dir=HERE) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        (stage / "train.jsonl").write_bytes(base_bytes + v00.jsonl_bytes(new))
        (stage / "new-witnesses.jsonl").write_bytes(v00.jsonl_bytes(witnesses))
        (stage / "rejections.jsonl").write_bytes(v00.jsonl_bytes(retries))
        report = dict(compared_banks=len(banks), overlaps_all_train=overlaps, new_geometries=len(new),
                      internal_duplicates=0, witness_success=len(witnesses),
                      witness_steps=sum(row["steps"] for row in witnesses),
                      rejections=Counter(row["reason"] for row in retries))
        (stage / "audit.json").write_bytes(v00.json_bytes(report))
        manifest = dict(
            id="E-0093", seed=SEED, paths_relative_to="Diplom", families=families,
            maps_per_station_count_pair=10,
            train=dict(path="results/E-0093/data/train.jsonl", rows=1000, sha256=v00.digest(stage / "train.jsonl")),
            dev=dict(path="results/E-0018/data/dev.jsonl", rows=100, sha256=v00.digest(E18 / "data/dev.jsonl")),
            val=dict(path="results/E-0020/split/validation-100.jsonl", rows=100, sha256=validation["sha256"],
                     purpose="frozen candidate evaluation only"),
            reward=dict(success=1, failure=0, per_step=0, gamma=1),
            hashes={p.name: v00.digest(p) for p in sorted(stage.iterdir()) if p.name != "train.jsonl"},
        )
        (stage / "manifest.json").write_bytes(v00.json_bytes(manifest))
        stage.rename(dest)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    build()
