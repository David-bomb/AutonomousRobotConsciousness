"""Paired terminal signal in saved train branches. There is no simulator here."""
from collections import Counter
import json
from pathlib import Path

root = Path(__file__).resolve().parent
result = {}
for run in ("Q01p", "Q01"):
    counts = Counter()
    for path in sorted((root/"runs"/run).glob("case-*.json")):
        row = json.loads(path.read_bytes())
        counts["maps"] += 1
        for state in row["states"]:
            counts["states"] += 1
            varying = []
            for continuation in (0, 1):
                branches = [b for b in state["branches"] if b["continuation"] == continuation]
                values = {b["status"] == "SUCCESS" for b in branches}
                varying.append(len(values) == 2)
                counts[f"terminal_separates_{continuation}"] += varying[-1]
            counts["terminal_separates_either"] += any(varying)
            counts["terminal_separates_both"] += all(varying)
    result[run] = dict(counts)
path = root/"paired-terminal-signal.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result))

