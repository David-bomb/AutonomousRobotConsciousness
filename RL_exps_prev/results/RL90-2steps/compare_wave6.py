"""Apply the registered four-block rule to complete paired physical episodes."""
import argparse
import json

from choose_wave6 import totals, version_totals
from prepare_wave3 import HERE, digest, encode, put


def outcomes(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    indexed = {row["geometry"]: row for row in rows}
    assert len(rows) == len(indexed) == 100, path
    return indexed


def main(wave=6):
    registration = HERE / f"wave{wave}-candidates.json"
    spec = json.loads(registration.read_bytes())
    bank_directory = HERE / ("development-new" if wave == 6 else "development-seven")
    heldout_registration = HERE/"fresh-development.json" if wave == 6 else bank_directory/"manifest.json"
    assert digest(heldout_registration) == spec["heldout"]
    assert digest(HERE / f"wave{wave}-plan.json") == spec["rule"]
    for name, expected in spec["files"].items():
        assert digest(HERE / name) == expected, name
    directory = HERE / ("fresh-runs" if wave==6 else "fresh-seven-runs")
    manifest = json.loads((bank_directory / "manifest.json").read_bytes())["banks"]
    references = []
    for i in range(1, 5):
        name = f"block-{i}.jsonl"
        bank = bank_directory / name
        assert digest(bank) == manifest[name]["sha256"]
        baseline = outcomes(directory / "wave4-0" / name)
        assert baseline.keys() == outcomes(bank).keys()
        references.append(baseline)
    prior = [sum(r["outcome"] == "SUCCESS" for r in b.values()) for b in references]
    candidates = []
    eligible = []
    for family, idx in spec["candidates"]:
        scores = totals(family, "dev", 100) if wave==6 else version_totals(family, "dev", 100)
        dev = scores[idx]["wins"]
        wins = []
        pairs = []
        for i, base in enumerate(references, 1):
            runs = outcomes(directory / f"{family}-{idx}" / f"block-{i}.jsonl")
            assert runs.keys() == base.keys()
            rescued = lost = 0
            for geometry, record in runs.items():
                other = base[geometry]
                assert record["id"] == other["id"]
                assert len(bytes.fromhex(record["actions"])) == record["steps"]
                success = record["outcome"] == "SUCCESS"
                previous = other["outcome"] == "SUCCESS"
                rescued += success and not previous
                lost += previous and not success
            wins.append(prior[i-1] + rescued - lost)
            pairs.append(dict(rescued=rescued, lost=lost))
        passed = dev >= 87 and sum(wins) >= sum(prior) + 4 and all(w >= b - 4 for w, b in zip(wins, prior))
        result = dict(family=family, id=idx, dev=dev, fresh=wins, paired=pairs, eligible=passed)
        candidates.append(result)
        if passed:
            eligible.append(result)
    # In a complete tie, retain the order frozen on the training selection.
    winner = max(eligible, key=lambda r: (min(r["fresh"]), sum(r["fresh"]), r["dev"]), default=None)
    report = dict(registration=digest(registration), baseline=prior, candidates=candidates,
                  promoted=[winner["family"], winner["id"]] if winner else None)
    put(HERE / f"wave{wave}-decision.json", encode(report))
    print(report, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wave",type=int,choices=(6,7),default=6)
    main(parser.parse_args().wave)
