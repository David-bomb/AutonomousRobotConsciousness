"""Audit new Diplom map splits using geometry only. Return 0 for clean, 1 for collision."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


MAP_BANKS = {
    "diverse_v2": ("maze/datasets/diverse-100.jsonl", 100),
    "historical_I": ("results/ARC-dot/source/ARC-stress-100/maps.jsonl", 100),
    "historical_II": ("results/E-0007/fresh.jsonl", 100),
    "historical_III": ("results/E-0009/fresh.jsonl", 100),
    "old_train": ("maze/datasets/train.jsonl", 90),
    "old_val": ("maze/datasets/val.jsonl", 36),
    "old_dev_E0017": ("results/E-0017/dev-bank/dev.jsonl", 100),
}
DIVERSE_LF = "76ade35e9e76a6e03f7fc053aa2eb3d037c9a7c4c8d4d95f2eac10b41de36990"
ARC = "results/ARC-dot/source/"
HASH_BANKS = {
    "E0002_first": ("results/E-0002/evaluation.json", 112),
    "E0002_confirmation": ("results/E-0002/confirmation.json", 112),
    "E0003": ("results/E-0003/paired.json", 112),
    "E0004": (ARC + "ARC-frontier-experiment/measurements/holdout/diagnosis.json", 100),
    "E0005": (ARC + "ARC-frontier-reserve/measurements/diagnosis.json", 100),
    "E0006": (ARC + "ARC-frontier-auto/measurements/fresh/C-diagnosis.json", 100),
}


def validated_rows(rows):
    if not isinstance(rows, (tuple, list)) or not rows or not isinstance(rows[0], str) or not rows[0]:
        raise ValueError("Empty grid or unsupported grid representation")
    width = len(rows[0])
    if any(not isinstance(row, str) or len(row) != width or set(row) - set("#.ABFR") for row in rows):
        raise ValueError("Expected rectangular #.ABFR map")
    return tuple(rows)


def shape(rows):
    """Canonical geometry in the published hash convention, with a single-wall border.

    DFS-based E-0002..6 builders visit all odd lattice cells inside a one-cell
    boundary. Reinstating this one border also enables comparison with their
    published untrimmed hashes when the original grids were not archived.
    """
    rows = validated_rows(rows)
    binary = tuple(re.sub("[^#]", ".", row) for row in rows)
    occupied = [i for i, row in enumerate(binary) if "." in row]
    if not occupied:
        raise ValueError("No road cells in map")
    relevant = binary[occupied[0]:occupied[-1] + 1]
    left = min(row.index(".") for row in relevant if "." in row)
    right = max(row.rindex(".") for row in relevant if "." in row) + 1
    border = "#" * (right - left + 2)
    padded = (border, *("#" + row[left:right] + "#" for row in relevant), border)
    forms = []
    for _ in range(4):
        forms.extend(("\n".join(padded), "\n".join(reversed(padded))))
        padded = tuple("".join(col) for col in zip(*reversed(padded)))
    return sha256(min(forms).encode("ascii")).hexdigest()


def records(raw, path):
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            grid = row["grid"] if "grid" in row else row["lines"][2:]
            yield number, row, validated_rows(grid)
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"{path}:{number}: invalid grid record") from err


def source_summary(path, raw, count, expected=None):
    if count == 0 or (expected is not None and count != expected):
        raise ValueError(f"{path}: expected {expected or 'at least one'} maps, found {count}")
    return {"source": str(path), "records": count, "sha256": sha256(raw).hexdigest()}


def audit(train, dev, diplom):
    sources = {}
    references = defaultdict(set)
    splits = {}
    for label, path in (("train", train), ("dev", dev)):
        bank = defaultdict(list)
        families = Counter()
        services = Counter()
        raw = path.read_bytes()
        for number, row, grid in records(raw, path):
            name = row.get("name", row.get("id", number))
            bank[shape(grid)].append({"line": number, "name": name})
            families[str(row.get("family", "(unspecified)"))] += 1
            text = "".join(grid)
            services[f"{text.count('F')}/{text.count('R')}"] += 1
        sources[label] = source_summary(path, raw, sum(map(len, bank.values())))
        sources[label].update(unique_shapes=len(bank), families=dict(families), service_pairs=dict(services))
        splits[label] = bank

    for label, (relative, expected) in MAP_BANKS.items():
        path = diplom / relative
        raw = path.read_bytes()
        if label == "diverse_v2" and sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != DIVERSE_LF:
            raise ValueError("Diverse v2 canonical LF SHA-256 mismatch")
        fingerprints = [shape(grid) for _, _, grid in records(raw, path)]
        sources[label] = source_summary(relative, raw, len(fingerprints), expected)
        sources[label]["unique_shapes"] = len(set(fingerprints))
        for key in fingerprints:
            references[key].add(label)

    catalog = {}
    for path in sorted((diplom / "maze/levels").glob("*.txt")):
        raw = path.read_bytes()
        key = shape(raw.decode("utf-8-sig").splitlines()[2:])
        catalog[path.name] = {"sha256": sha256(raw).hexdigest(), "geometry": key}
        references[key].add("catalog")
    manifest_path = diplom / "maze/datasets/test-manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    if set(manifest) != {Path(name).stem for name in catalog}:
        raise ValueError("Catalogue files and manifest IDs differ")
    sources["catalog"] = source_summary("maze/levels/*.txt", manifest_raw, len(catalog), 10)
    sources["catalog"]["manifest"] = "maze/datasets/test-manifest.json"
    sources["catalog"]["files_sha256"] = {name: item["sha256"] for name, item in catalog.items()}
    sources["catalog"]["unique_shapes"] = len({item["geometry"] for item in catalog.values()})

    for label, (relative, expected) in HASH_BANKS.items():
        raw = (diplom / relative).read_bytes()
        data = json.loads(raw)
        if isinstance(data, list):
            published = [r["geometry"] for r in data]
        elif label == "E0004":
            published = data["splits"]["holdout"].values()
        else:
            published = data["geometries"].values()
        sources[label] = source_summary(relative, raw, len(published), expected)
        sources[label]["unique_shapes"] = len(set(published))
        for key in published:
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError(f"{relative}: malformed published fingerprint")
            references[key].add(label)

    overlaps = []
    for key in sorted(splits["train"].keys() | splits["dev"].keys()):
        members = {label: bank[key] for label, bank in splits.items() if key in bank}
        old = sorted(references.get(key, ()))
        if old or sum(map(len, members.values())) > 1:
            overlaps.append({"shape": key, "new": members, "references": old})
    return {
        "geometry": "Ignore A/B/F/R, crop outer all-wall rows and columns, add a one-wall border, D4 min, SHA-256",
        "sources": sources, "unique_reference_shapes": len(references),
        "distinct_overlapping_shapes": len(overlaps), "overlaps": overlaps, "clean": not overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "diplom", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.train, args.dev, args.diplom)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("clean", "distinct_overlapping_shapes", "unique_reference_shapes")}))
    return int(not result["clean"])


if __name__ == "__main__":
    raise SystemExit(main())
