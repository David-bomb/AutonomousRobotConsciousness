"""Reconcile two completed E-0084 counts without running either implementation."""

import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--own", required=True, type=Path)
    args = parser.parse_args()
    measured, own_sha = load(args.own / "counts.json")
    matrix, matrix_sha = load(args.own / "matrix.json")
    lock, lock_sha = load(args.own / "source-lock.json")
    other, other_sha = load(args.runs / "COV-COUNT" / "result.json")
    pins, pins_sha = load(args.runs / "COV-LOCK" / "pins.json")
    differences = []

    def compare(field, left, right):
        if left != right:
            differences.append({"field": field, "own": left, "published": right})

    compare("own matrix hash", matrix_sha, measured["matrix_sha256"])
    compare("own lock hash", lock_sha, measured["lock_sha256"])
    compare("source pins", {k: v["sha256"] for k, v in lock["sources"].items()}, pins["files"])
    compare("manifest", lock["manifest_sha256"], pins["registry"])
    compare("bank", lock["dev_sha256"], pins["bank"])
    for group, counterpart in [("early13", "earlier"), ("extra19", "additional"), ("all32", "combined")]:
        g, ref = measured["groups"][group], other[counterpart]
        compare(group + ".single", g["best_one"], ref["best"])
        compare(group + ".family", g["family_ceiling"], ref["family_bound"])
        compare(group + ".map", g["map_ceiling"], ref["any"])
        compare(group + ".policies", g["individual_success"], ref["policies"])
        compare(group + ".unique", {k: len(v) for k, v in g["exclusive"].items()}, ref["unique"])
        compare(group + ".multiplicity", {k: v for k, v in g["solver_histogram"].items() if v},
                {k: v for k, v in ref["multiplicity"].items() if v})
        compare(group + ".family names", sorted(g["per_family"]), sorted(ref["families"]))
        for family, f in g["per_family"].items():
            compare(group + "." + family, [f["best"], f["union"], sorted(f["best_labels_in_order"])],
                    [ref["families"][family]["best"], ref["families"][family]["any"],
                     sorted(ref["families"][family]["best_names"])])
        chosen = set(g["labels"])
        by_map = {row["name"]: [label for label, success in zip(matrix["columns"], row["success"])
                                if success and label in chosen] for row in matrix["rows"]}
        compare(group + ".map membership", by_map, ref["per_map"])
    for row in measured["exact_k_all32"]:
        k = str(row["k"])
        compare("k=" + k, {"score": row["coverage"], "first": row["first_by_registry_order"],
                          "ties": row["optimal_subsets"], "combinations": row["subsets"]}, other["best_groups"][k])
    report = {"counts_sha256": own_sha, "matrix_sha256": matrix_sha, "reference_counts_sha256": other_sha,
              "reference_lock_sha256": pins_sha, "maps": len(matrix["rows"]), "columns": len(matrix["columns"]),
              "differences": differences}
    with (args.own / "reconciliation.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Discrepancies: {len(differences)}")
    raise SystemExit(bool(differences))


if __name__ == "__main__":
    main()
