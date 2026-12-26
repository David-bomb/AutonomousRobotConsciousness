"""Чем выигранные и проигранные карты выбранных сетей отличаются от фазы 176."""
from pathlib import Path
from collections import Counter
import json
from service_dev_cohort import OUT, ROOT, checked, require, sha

INPUT = OUT / "coverage-80-194.json"
CATEGORIES = ROOT / "service-analysis-20261213/definitions.json"


def compare(rows, other, categories):
    require(rows.keys() == other.keys() == categories.keys() and len(rows) == 100, "dev")
    counts = dict(gained=Counter(), lost=Counter())
    for name in sorted(rows):
        ref, now = rows[name], other[name]
        if ref["success"] == now["success"]:
            continue
        won, failed = (now,ref) if now["success"] else (ref,now)
        dst = counts["gained" if now["success"] else "lost"]
        offset = next(i for i, (x, y) in enumerate(zip(ref["commands"], now["commands"])) if x != y)
        dst.update([categories[name]["kind"], failed["status"]])
        dst.update(n=1, first=int(offset == 0), serviced=int(bool(won["services"])))
    return counts


def main():
    review = json.loads(INPUT.read_bytes())
    require(review["code"] == sha((ROOT/"service_coverage49.py").read_bytes()), INPUT)
    check = checked(OUT/"audit/through-194.json", review["audit"])
    types = json.loads(CATEGORIES.read_bytes())
    require(types["dev"] == json.loads((ROOT/"data-check.json").read_bytes())["dev"], CATEGORIES)
    def rows(i, folder, weights):
        p = checked(OUT/f"audit/phase-{i}.json", check["phases"][str(i)])["points"][folder]
        require(p["weights"] == weights, folder)
        return {x["name"]: x for x in checked(ROOT/folder/"dev/rides.json", p["tapes"]["dev"])}
    ref = rows(176, review["reference"], review["weights"])
    result = []
    for p in review["candidates"]:
        diffs = compare(ref, rows(p["phase"], p["point"], p["weights"]), types["maps"])
        require(diffs["gained"]["n"] == p["additional"] and diffs["lost"]["n"] == p["missing"], p["point"])
        result.append(dict(**p, **diffs))
    out = OUT/"coverage-80-194-differences.json"
    payload = dict(source=sha(INPUT.read_bytes()), tool=sha(Path(__file__).read_bytes()), categories=sha(CATEGORIES.read_bytes()),
                   scope="Saved dev rides only. First divergence may precede further changes. Counts are descriptive.",
                   rows=result)
    if not out.exists():
        with out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
    require(json.loads(out.read_bytes()) == payload, out)
    print(len(result), "paired outcome counts checked")


if __name__ == "__main__":
    main()
