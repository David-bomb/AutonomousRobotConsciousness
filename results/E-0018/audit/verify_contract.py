"""Verify the geometry audit and resource alias on independent synthetic controls."""
import argparse
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

from audit_splits import HASH_BANKS, audit, shape


def independent_shape(grid):
    """Canonical list of road coordinates (a different encoding from the auditor)."""
    points = [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c != "#"]
    variants = []
    for swap in (False, True):
        for sx in (-1, 1):
            for sy in (-1, 1):
                mapped = [(sx * (y if swap else x), sy * (x if swap else y)) for x, y in points]
                left, top = min(x for x, _ in mapped), min(y for _, y in mapped)
                variants.append(tuple(sorted((x - left, y - top) for x, y in mapped)))
    return min(variants)


def audit_controls(diplom):
    # All rectangular 2x3 and 3x3 patterns with at least one road.
    actual, oracle = {}, {}
    examined = 0
    for width, height in ((3, 2), (3, 3)):
        for mask in range(1, 1 << (width * height)):
            grid = tuple("".join("." if mask & (1 << (width*y + x)) else "#" for x in range(width))
                         for y in range(height))
            key, reference = shape(grid), independent_shape(grid)
            assert actual.setdefault(key, reference) == reference
            assert oracle.setdefault(reference, key) == key
            examined += 1
    record = json.loads((diplom / "maze/datasets/train.jsonl").read_bytes().splitlines()[0])
    grid = record["lines"][2:]
    rotated = ["".join(col) for col in zip(*grid[::-1])]
    remodeled = ["".join("F" if c != "#" else c for c in row[::-1]) for row in rotated]
    border = "#" * (len(remodeled[0]) + 3)
    padded = [border, *["#" + row + "##" for row in remodeled], border, border]
    with TemporaryDirectory() as temp:
        train, dev = (Path(temp) / name for name in ("train.jsonl", "dev.jsonl"))
        row = lambda name, array: json.dumps({"name": name, "grid": array}) + "\n"
        train.write_text(row("probe_a", grid) + row("probe_b", padded), encoding="utf-8")
        dev.write_text(row("probe_c", remodeled), encoding="utf-8")
        result = audit(train, dev, diplom)
    assert not result["clean"] and len(result["overlaps"]) == 1
    collision = result["overlaps"][0]
    assert [len(collision["new"][s]) for s in ("train", "dev")] == [2, 1]
    assert "old_train" in collision["references"]
    return dict(binary_patterns=examined, equivalence_classes=len(oracle),
                public_positive_control=collision, matched_oracle=True)


def resource_alias():
    from maze.environment import Environment, Status
    from maze.interface import Move, Observation
    from maze.levels import Level

    def environment(fuel, health):
        return Environment(Level.parse(f"Resource alias\n{fuel} {health}\n#######\n#FAR.B#\n#######"))

    visible = tuple(field.name for field in fields(Observation) if field.name not in ("fuel", "health"))
    a, b = environment(1, 100), environment(100, 1)
    assert all(getattr(a.view, field) == getattr(b.view, field) for field in visible)

    def finish(stock, moves):
        env = environment(*stock)
        for move in moves:
            if env.status == Status.RUNNING:
                env.step(move)
        return env

    # Low fuel can survive its first attempted move only by entering the station to the west.
    survivors = [m for m in Move if finish((1, 100), [m]).status == Status.RUNNING]
    assert survivors == [Move.WEST]
    assert finish((1, 100), [Move.WEST] + [Move.EAST]*4).status == Status.SUCCESS
    # From the west station on tick 1, every possible second action loses with low health.
    outcomes = {m.name: finish((100, 1), [Move.WEST, m]).status.name for m in Move}
    assert set(outcomes.values()) == {"BROKEN"}
    assert finish((100, 1), [Move.EAST]*3).status == Status.SUCCESS
    return dict(equal_public_fields=list(visible), low_fuel_surviving_first=[m.name for m in survivors],
                low_health_after_west=outcomes, witnessed_finishes={"1/100": "WEEEE", "100/1": "EEE"},
                equal_prior_one_episode_blind_upper_bound=0.5,
                scope="Only the synthetic two-case mixture with a common policy and no case identity.")


def legacy_check(diplom):
    """Rebuild the five historical IID samples and check the published digests."""
    from maze.datasets import development_sets, geometry
    from scripts.audit_automaton import independent_cases

    train, val = development_sets()
    used = set()
    verified = {}
    for label, seed in (("E0002_first", 25112026), ("E0002_confirmation", 25112027),
                        ("E0004", 91462713), ("E0005", 68319041), ("E0006", 52718463)):
        bank = independent_cases(train, val, seed, used)
        grid_hashes = {geometry(case.level.grid) for case in bank}
        assert grid_hashes == {shape(case.level.grid) for case in bank}
        source = json.loads((diplom / HASH_BANKS[label][0]).read_bytes())
        if isinstance(source, list):
            published = {row["geometry"] for row in source}
            grid_hashes.update(geometry(case.level.grid) for case in val if case.stage == 3)
        elif label == "E0004":
            published = set(source["splits"]["holdout"].values())
        else:
            published = set(source["geometries"].values())
        assert grid_hashes == published
        used.update(grid_hashes)
        verified[label] = {"seed": seed, "regenerated": len(bank), "published_match": len(published)}
        if label == "E0002_confirmation":
            paired = json.loads((diplom / HASH_BANKS["E0003"][0]).read_bytes())
            assert {row["geometry"] for row in paired} == published
            verified["E0003"] = {"same_as": label, "published_match": len(published)}
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diplom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.diplom.resolve()))
    source_files = ("maze/environment.py", "maze/interface.py", "maze/grid.py", "maze/memory.py",
                    "maze/levels.py", "maze/datasets.py", "scripts/make_sarsa_maps.py",
                    "scripts/audit_automaton.py", "results/diverse-maps-100/verify.py",
                    "docs/decisions/0012-final-navigation-test.md")
    report = dict(python=platform.python_version(), audit=audit_controls(args.diplom), alias=resource_alias(),
                  regenerated_control_hashes=legacy_check(args.diplom),
                  sources_sha256={f: sha256((args.diplom/f).read_bytes()).hexdigest() for f in source_files})
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k:report["audit"][k] for k in ("binary_patterns", "equivalence_classes", "matched_oracle")}))


if __name__ == "__main__":
    main()
