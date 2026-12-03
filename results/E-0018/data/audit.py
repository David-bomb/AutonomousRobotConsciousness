"""Rebuild each map and verify its resource class and distances with native Diplom physics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from generate import build, dump, Retry


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--diplom", type=Path, default=Path("C:/Users/David/University/Diplom"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.diplom.resolve()))
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.grid import wave
    from maze.interface import Move

    root = args.corpus
    metadata = read_lines(root/"measurements.jsonl")
    summary = json.loads((root/"summary.json").read_text(encoding="utf-8"))
    indexed = {}
    for split in summary["splits"]:
        actual = root/f"{split}.jsonl"
        assert sha256(actual) == summary["splits"][split]["sha256"]
        rows = read_lines(actual)
        assert len(rows) == summary["splits"][split]["total"]
        for row in rows:
            assert row["name"] not in indexed
            indexed[row["name"]] = row
    seen = set()
    rejections = []
    families = {}
    for item in metadata:
        original = indexed.pop(item["name"])
        assert set(original) == {"name","family","grid","fuel","health"}
        assert original["family"] == item["family"]
        rng = random.Random(item["seed"])
        for attempt in range(item["rejected_candidates"]+1):
            try:
                data, path, _, fingerprint, _ = build(
                    item["family"], item["fuel_stations"], item["repair_stations"], rng, seen)
            except Retry as exc:
                rejections.append(dict(name=item["name"],seed=item["seed"],attempt=attempt+1,reason=str(exc)))
                continue
            assert attempt == item["rejected_candidates"]
            break
        else:
            raise RuntimeError(f"No reconstructed map: {item['name']}")
        assert fingerprint == item["walls"] and fingerprint not in seen
        seen.add(fingerprint)
        assert all(original[k] == v for k,v in data.items())
        grid = data["grid"]
        assert sum(row.count("F") for row in grid) == item["fuel_stations"]
        assert sum(row.count("R") for row in grid) == item["repair_stations"]
        level_text = [item["name"], f"{data['fuel']} {data['health']}"]
        level = Level.parse("\n".join(level_text+grid))
        distances = {p:d for p,d,_ in wave(level.grid,[level.start])}
        assert len(distances) == sum(len(row)-row.count("#") for row in grid)
        shortest = distances[level.goal]
        assert shortest == item["shortest"]
        # Refills cannot be dispensed with when depletion precedes even the shortest possible finish.
        necessary = {sym for sym, initial, period in (("F",level.fuel,1),("R",level.health,2))
                     if initial*period < shortest}
        assert necessary == set(item["necessarily_used"])
        # Remove every other station simultaneously. Success then proves all unclaimed refills optional.
        stripped = [row.translate(str.maketrans({s:"." for s in "FR" if s not in necessary})) for row in grid]
        check = Environment(Level.parse("\n".join(level_text+stripped)))
        for a,b in zip(path,path[1:]):
            check.step(Move((b[0]-a[0], b[1]-a[1])))
            assert check.position == b
        assert check.status == Status.SUCCESS and check.steps == item["moves"]
        if item["family"] == "trees":
            # Every tree has V-1 orthogonal edges. With connectivity this also rules out diagonal squares.
            edges = sum((x+1,y) in distances for x,y in distances)+sum((x,y+1) in distances for x,y in distances)
            assert edges == len(distances)-1
        families.setdefault(item["family"], []).append(shortest)
    assert not indexed
    assert len(seen) == summary["unique_geometries"]
    assert Counter(row["reason"] for row in rejections) == summary["rejections"]
    dump(root/"rejected.jsonl", rejections)
    shape_stats = {}
    for split in summary["splits"]:
        members = [x for x in metadata if x["split"] == split]
        ranges = {key:[min(x[key] for x in members),max(x[key] for x in members)]
                  for key in ("fuel","health","width","height","shortest","moves")}
        shape_stats[split] = dict(ranges=ranges,
            unordered_size_pairs=len({tuple(sorted((x["width"],x["height"]))) for x in members}),
            rounds_using_detours=sum(x["moves"]>x["shortest"] for x in members),
            max_combined_stations=max(x["fuel_stations"]+x["repair_stations"] for x in members))
    result = dict(validated=len(seen), native_shortest_and_complete_reachability=len(metadata),
        success_with_all_optional_services_disabled=len(metadata),reproduced_rejected_candidates=len(rejections),
        family_shortest_ranges={k:[min(v),max(v)] for k,v in families.items()},
        split_stats=shape_stats,
        native_source_hashes={p:sha256(args.diplom/"maze"/p) for p in
                              ("environment.py","grid.py","interface.py","memory.py","levels.py")})
    (root/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
