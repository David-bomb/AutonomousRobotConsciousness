"""Independent arithmetic for the 32 archived E18-dev outcome ledgers (E-0084)."""

import argparse
import hashlib
import itertools
import json
import math
import platform
from collections import Counter
from pathlib import Path


DEV = "E-0018/data/dev.jsonl"
MANIFEST = "E-0084/source-paths.json"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
MANIFEST_HASH = "012d926411457fca9dbad71f95ddc7bea2b7c262a1d9c4c5c0b37380a8a43688"
TERMINALS = {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_known(results, relative, expected=None):
    path = (results / relative).resolve()
    require(path.is_relative_to(results), f"path escapes results: {relative}")
    data = path.read_bytes()
    if expected is not None:
        require(sha(data) == expected, f"digest mismatch: {relative}")
    return data


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def ledger_rows(data):
    for line, raw in enumerate(data.splitlines(), start=1):
        try:
            yield line, json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"line {line}: {exc}") from exc


def index_dev(data):
    families = {}
    for line, row in ledger_rows(data):
        name, family = row["name"], row["family"]
        require(isinstance(name, str) and name and name not in families, f"invalid dev name on line {line}")
        require(isinstance(family, str) and family, f"invalid dev family on line {line}")
        families[name] = family
    sizes = Counter(families.values())
    require(len(families) == 100 and len(sizes) == 10 and set(sizes.values()) == {10}, "unexpected dev census")
    return families


def parse_outcomes(data, families, label):
    seen, finishes = set(), set()
    terminal_counts = Counter()
    for line, row in ledger_rows(data):
        name = row["name"]
        location = f"{label}:{line} {name}"
        require(name in families and name not in seen, f"{location}: unknown or repeated map")
        require(row["family"] == families[name], f"{location}: inconsistent family")
        require(row.get("bank", "dev") == "dev", f"{location}: inconsistent bank")
        status, success = row["status"], row["success"]
        require(status in TERMINALS, f"{location}: unknown status {status!r}")
        require(type(success) is int and success in (0, 1) and success == int(status == "SUCCESS"),
                f"{location}: status/success mismatch")
        steps, moves = row["steps"], row["moves"]
        require(type(steps) is int and steps >= 0 and isinstance(moves, str) and steps == len(moves),
                f"{location}: invalid step count")
        require(all(command in "01234567" for command in moves), f"{location}: invalid move")
        seen.add(name)
        terminal_counts[status] += 1
        if status == "SUCCESS":
            finishes.add(name)
    require(seen == set(families), f"{label}: missing {sorted(families.keys() - seen)}")
    return finishes, dict(sorted(terminal_counts.items()))


def group_coverage(labels, columns, families):
    solved_by = {name: [label for label in labels if name in columns[label]] for name in families}
    union = set.union(*(columns[label] for label in labels))
    histogram = Counter(map(len, solved_by.values()))
    single_counts = {label: len(columns[label]) for label in labels}
    best_one = max(single_counts.values())
    unique = {}
    for label in labels:
        without = set().union(*(columns[other] for other in labels if other != label))
        unique[label] = sorted(union - without)
    per_family = {}
    for family in dict.fromkeys(families.values()):
        maps = {name for name, f in families.items() if f == family}
        counts = {label: len(maps & columns[label]) for label in labels}
        best = max(counts.values())
        per_family[family] = {
            "union": len(maps & union), "best": best,
            "best_labels_in_order": [label for label in labels if counts[label] == best], "counts": counts,
        }
    family_ceiling = sum(item["best"] for item in per_family.values())
    require(best_one <= family_ceiling <= len(union), "upper bounds out of order")
    require(sum(row["union"] for row in per_family.values()) == len(union), "family union mismatch")
    require(len(union) == len(families) - histogram[0], "map/union mismatch")
    require(sum(n * maps for n, maps in histogram.items()) == sum(single_counts.values()), "marginal mismatch")
    require(sum(map(len, unique.values())) == histogram[1], "exclusive contribution mismatch")
    return {
        "labels": labels, "individual_success": single_counts, "best_one": best_one,
        "best_one_labels_in_order": [label for label in labels if single_counts[label] == best_one],
        "family_ceiling": family_ceiling, "per_family": per_family, "map_ceiling": len(union),
        "solved": sorted(union), "unsolved": sorted(families.keys() - union), "exclusive": unique,
        "solver_histogram": {str(n): histogram[n] for n in range(len(labels) + 1)},
    }


def exact_k(labels, columns, union_cap, best_one):
    solutions = []
    for k in range(1, 6):
        best, ties, counted = -1, 0, 0
        for combination in itertools.combinations(labels, k):
            covered = set.union(*(columns[label] for label in combination))
            value = len(covered)
            counted += 1
            if value > best:
                best, ties, first, witness = value, 1, combination, covered
            elif value == best:
                ties += 1
        require(counted == math.comb(len(labels), k), f"k={k}: incomplete enumeration")
        require(best <= union_cap and (not solutions or best >= solutions[-1]["coverage"]), "invalid k bound")
        solutions.append({"k": k, "subsets": counted, "coverage": best, "optimal_subsets": ties,
                          "first_by_registry_order": first, "solved": sorted(witness)})
    require(solutions[0]["coverage"] == best_one, "best one mismatch")
    return solutions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "count"))
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base, out = args.results.resolve(), args.out.resolve()
    manifest = json.loads(read_known(base, MANIFEST, MANIFEST_HASH))
    dev = read_known(base, DEV, DEV_HASH)
    families = index_dev(dev)
    labels = list(manifest)
    require(len(labels) == 32 and len(set(manifest.values())) == 32, "unexpected manifest")
    lock_path = out / "source-lock.json"
    code_hash = sha(Path(__file__).read_bytes())
    if args.stage == "lock":
        frozen = {label: {"path": rel, "sha256": sha(read_known(base, rel))} for label, rel in manifest.items()}
        write_json(lock_path, {"manifest_sha256": MANIFEST_HASH, "dev_sha256": DEV_HASH,
                               "verifier_sha256": code_hash, "python": platform.python_version(),
                               "labels": labels, "sources": frozen})
        return
    lock = json.loads(lock_path.read_bytes())
    require(lock["labels"] == labels and lock["verifier_sha256"] == code_hash, "label order or verifier changed")
    require(lock["manifest_sha256"] == MANIFEST_HASH and lock["dev_sha256"] == DEV_HASH, "fixed inputs changed")
    columns, terminals = {}, {}
    for label, rel in manifest.items():
        expected = lock["sources"][label]
        require(expected["path"] == rel, f"{label}: path changed")
        columns[label], terminals[label] = parse_outcomes(read_known(base, rel, expected["sha256"]), families, label)
    matrix = {
        "columns": labels, "rows": [{"name": name, "family": family, "success": [
            int(name in columns[label]) for label in labels]} for name, family in families.items()],
    }
    groups = {name: group_coverage(subset, columns, families)
              for name, subset in [("early13", labels[:13]), ("extra19", labels[13:]), ("all32", labels)]}
    old, full = groups["early13"], groups["all32"]
    new_maps = sorted(set(full["solved"]) - set(old["solved"]))
    newly_solved_by = {name: [label for label in labels[13:] if name in columns[label]] for name in new_maps}
    best_sets = exact_k(labels, columns, full["map_ceiling"], full["best_one"])
    matrix_path = out / "matrix.json"
    write_json(matrix_path, matrix)
    write_json(out / "counts.json", {
        "lock_sha256": sha(lock_path.read_bytes()), "matrix_sha256": sha(matrix_path.read_bytes()),
        "groups": groups, "terminals": terminals, "exact_k_all32": best_sets, "new_maps_solvers": newly_solved_by,
        "gain": len(new_maps), "gain_at_least_four": len(new_maps) >= 4,
        "map_ceiling_at_least_85": full["map_ceiling"] >= 85,
    })


if __name__ == "__main__":
    main()
