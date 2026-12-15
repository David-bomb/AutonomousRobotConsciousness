"""Пересчёт метрики коротких стартов по сохранённым train-лентам без перезаписи опытов."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SHORT = re.compile(r".+-short[0-9]+$")


def recount(folder):
    total = Counter()
    tapes = sha256()
    for path in sorted(folder.glob("b*/train.jsonl")):
        payload = path.read_bytes()
        tapes.update(path.parent.name.encode() + b"\0" + sha256(payload).digest())
        total["blocks"] += 1
        for line in payload.splitlines():
            row = json.loads(line)
            if not SHORT.fullmatch(row["name"]):
                continue
            won = row["status"] == "SUCCESS"
            if (row["success"] != won or row["steps"] != len(row["commands"])
                    or row["qualified"] and not won):
                raise ValueError(f"Inconsistent train tape {path} / {row['name']}")
            total["short"] += 1
            total["finishes"] += won
            total["old_qualified"] += row["qualified"]
            if not won:
                continue
            exact = row["steps"] == row["shortest"]
            if exact and row["actual_return"] != 1:
                raise ValueError(f"Wrong shortest return in {path}")
            total["shortest"] += exact
            if not row["qualified"]:
                cause = {1:"length", 2:"junction", 4:"service", 5:"service"}[row["stage"]]
                total[cause] += 1
                total[cause+"_shortest"] += exact
    if total["finishes"] != sum(total[k] for k in ("old_qualified","length","junction","service")):
        raise ValueError("Lost a class of successful rides")
    return dict(total, train_sha256=tapes.hexdigest())


def report():
    result = {}
    for experiment in ("E-0101", "E-0102"):
        root = HERE.parent/experiment
        arms = sorted({p.parent.parent for p in root.glob("*/b*/train.jsonl")})
        if not arms:
            raise ValueError(f"No training logs for {experiment}")
        details = {arm.name:recount(arm) for arm in arms}
        totals = Counter()
        for record in details.values():
            totals.update({k:v for k,v in record.items() if k != "train_sha256"})
        result[experiment] = dict(totals=totals, branches=details)
    return result


if __name__ == "__main__":
    result = report()
    amendment = HERE/"short-navigation-audit.json"
    if amendment.exists():
        if json.loads(amendment.read_bytes()) != result:
            raise ValueError("Training logs differ from the recorded audit")
    else:
        with amendment.open("x", encoding="utf-8", newline="\n") as out:
            print(json.dumps(result, indent=2), file=out)
    for key, value in result.items():
        print(key, value["totals"])
