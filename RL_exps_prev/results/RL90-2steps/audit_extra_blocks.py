"""Verify a newly registered family against the preserved cross-project geometry inventory."""
import argparse
import json
from bank_exclusions import fingerprints
from prepare_wave3 import HERE, digest, encode, put


def locate(name):
    direct = HERE / name
    if direct.is_file():
        return direct
    study, suffix = name.split("/", 1)
    worker = HERE.parent / ("diplom-rl90-" + study) / suffix
    if not worker.is_file():
        raise FileNotFoundError(name)
    return worker


def verify(tag, names):
    previous = HERE / "late-map-separation.json"
    record = json.loads(previous.read_bytes())
    earlier = locate("belief-rollout/closed-loop-worlds/excluded-before-cold.txt")
    assert digest(earlier) == record["earlier_sha256"]
    known = fingerprints(earlier)
    for name, summary in record["blocks"].items():
        path = locate(name)
        keys = fingerprints(path)
        assert digest(path) == summary["sha256"] and len(keys) == summary["unique"]
        assert not known.intersection(keys)
        known.update(keys)
    previous_count = len(known)
    blocks = {}
    for name in names:
        path = locate(name)
        keys = fingerprints(path)
        assert len(keys) == 100 and not known.intersection(keys), name
        known.update(keys)
        blocks[name] = dict(sha256=digest(path), unique=len(keys))
    receipt = dict(previous_unique=previous_count, previous_receipt=digest(previous),
                   blocks=blocks, overlaps=0, total_unique=len(known))
    put(HERE / ("extra-map-separation-" + tag + ".json"), encode(receipt))
    print(previous_count, "+", len(names), "new blocks", len(known), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    verify(args.tag, args.names)
