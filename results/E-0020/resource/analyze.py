"""Paired analysis of recorded development outcomes without new simulator calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DEV = ("R00A", "R00", "R01D", "R02D4", "R02D8")
OFFSETS = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1))


def rows(phase):
    return [json.loads(line) for line in (RUNS / phase / "episodes.jsonl").read_text().splitlines()]


def aggregate(records):
    failed = [r for r in records if not r["success"]]
    def repeats(r):
        return len(r["services"]) - len({(x, y) for _, _, x, y in r["services"]})
    def loop(r):
        trace = r["moves"]
        for period in range(2, 17):
            part = trace[-period:]
            if len(trace) < 3 * period or part * 3 != trace[-3 * period:]:
                continue
            if tuple(map(sum, zip(*(OFFSETS[int(i)] for i in part)))) == (0, 0):
                return True
        return False
    return dict(n=len(records), successes=len(records)-len(failed),
                statuses=dict(Counter(r["status"] for r in records)),
                families=dict(sorted(Counter(r["family"] for r in records if r["success"]).items())),
                repeated_station_entries=sum(map(repeats, records)),
                repeated_station_entries_failed=sum(map(repeats, failed)),
                failed_with_reentry=sum(repeats(r) > 0 for r in failed),
                failed_with_terminal_loop=sum(map(loop, failed)),
                total_steps=sum(r["steps"] for r in records),
                proofs=[sum(r["positive_proofs"][k] for r in records) for k in (0, 1)])


def main():
    data = {phase: rows(phase) for phase in DEV}
    stats = {phase: aggregate(records) for phase, records in data.items()}
    best = max(DEV[2:], key=lambda phase: stats[phase]["successes"])
    pairs = {}
    for a, b in (("R00A", "R00"), ("R00", "R01D"), ("R00", "R02D4"), ("R00", "R02D8")):
        first = {r["name"]: r for r in data[a]}
        second = {r["name"]: r for r in data[b]}
        if len(first) != 100 or set(first) != set(second):
            raise ValueError(f"{a}/{b} pairing incomplete")
        gain = [n for n in second if second[n]["success"] > first[n]["success"]]
        lost = [n for n in second if second[n]["success"] < first[n]["success"]]
        pairs[f"{a}_to_{b}"] = dict(gained=gain, lost=lost, net=len(gain)-len(lost))
    for phase in ("R01P", "R02T"):
        stats[phase] = aggregate(rows(phase))
    meta = json.loads((RUNS / best / "manifest.json").read_text())
    stage, step = meta["source"]
    weights = RUNS / stage / f"step-{step}.pt"
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    if weight_hash != meta["source_sha256"]:
        raise ValueError("Selected weights differ from evaluation")
    for phase in DEV + ("R01P", "R02T"):
        directory = RUNS / phase
        checks = json.loads((directory / "summary.json").read_text())["artifacts"]
        for name, expected in checks.items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Hash mismatch in {phase}/{name}")
    result = dict(selected=best, weights=str(weights.relative_to(HERE)), sha256=weight_hash,
                  phases=stats, pairs=pairs)
    (HERE / "paired-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {f: v for f, v in data.items() if f != "families"} for k, data in stats.items()}))
    print({k: (len(v["gained"]), len(v["lost"]), v["net"]) for k, v in pairs.items()})


if __name__ == "__main__":
    main()
