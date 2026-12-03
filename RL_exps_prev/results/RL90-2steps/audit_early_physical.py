"""Replay every early sibling from its own real starting prefix in independent physics."""
from collections import Counter
import json
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put

sys.path.insert(0, str(HERE / "verify-wave4"))
from review import Board, Trip


def main():
    data = SURVEY / "early-physical-data"
    rows = (ROOT / "results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()[:600]
    total, groups = Counter(), {}
    for i, line in enumerate(rows):
        stem = f"{i:05}"
        row = json.loads(line)
        base = json.loads((SURVEY / "late-opportunity-data" / (stem + ".json")).read_bytes())
        record = json.loads((data / (stem + ".json")).read_bytes())
        prefix = bytes.fromhex(base["base"]["actions"])
        board = Board(row)
        rescued = lost = False
        with np.load(data / (stem + ".npz")) as bundle:
            assert row["geometry"] == record["geometry"] == base["geometry"] == str(bundle["geometry"])
            assert record["base"] == base["base"]["outcome"]
            assert len(record["forks"]) == len(bundle["labels"])
            for j, fork in enumerate(record["forks"]):
                t, selected = fork["t"], fork["selected"]
                assert selected == prefix[t] == int(bundle["prior"][j].argmax())
                partial = Trip(board)
                for a in prefix[:t]:
                    partial.step(a)
                legal = {a for a, dest in enumerate(board.table[partial.p]) if partial.p != dest}
                assert legal == set(map(int, fork["runs"])) == set(np.flatnonzero(bundle["labels"][j] >= 0))
                outcomes = []
                for key, result in fork["runs"].items():
                    a = int(key)
                    moves = bytes.fromhex(result["actions"])
                    assert a == moves[0]
                    trip = Trip(board)
                    for step in prefix[:t] + moves:
                        assert trip.status == "RUNNING"
                        trip.step(step)
                    assert trip.status == result["outcome"]
                    win = trip.status == "SUCCESS"
                    assert win == bool(bundle["labels"][j, a])
                    if a == selected:
                        assert moves == prefix[t:] and record["base"] == trip.status
                    outcomes.append(win)
                    total["episodes"] += 1
                    total["prefix_actions"] += t
                    total["suffix_actions"] += len(moves)
                mixed = any(outcomes) and not all(outcomes)
                rescued |= mixed and record["base"] != "SUCCESS"
                lost |= mixed and record["base"] == "SUCCESS"
                total["forks"] += 1
                total["mixed_forks"] += mixed
        result = dict(maps=1, base_success=int(record["base"] == "SUCCESS"),
                      salvage=int(rescued), at_risk=int(lost), sampled=int(bool(record["forks"])))
        total.update(result)
        for key in (row["tier"], row["family"]):
            groups.setdefault(key, Counter()).update(result)
    archive = HERE / "early-physical-trips.zip"
    paths = sorted([*data.glob("*.npz"), *data.glob("*.json")])
    assert len(paths) == 1200
    if not archive.exists():
        tmp = archive.with_suffix(".building")
        with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=4) as stream:
            for path in paths:
                stream.write(path, path.name)
        tmp.replace(archive)
    with ZipFile(archive) as stream:
        assert len(stream.namelist()) == 1200 and all(stream.read(p.name) == p.read_bytes() for p in paths)
    put(SURVEY / "early-physical-audit.json", encode(dict(total=total, groups=groups, archive=digest(archive),
        controls=digest(SURVEY / "early_physical.py"), physics=digest(HERE / "verify-wave4/review.py"))))
    print(total, flush=True)


if __name__ == "__main__":
    main()
