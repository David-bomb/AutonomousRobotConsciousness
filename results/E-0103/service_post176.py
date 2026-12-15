"""Измерить продолжения с весами GRPO фазы 176 на исходных учебных маршрутах."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from protocol import HERE, course, digest, read
from service_sequence176 import OUT as TRIAL, PARENTS, TAGS
import service_post49 as base

OUT = HERE / "post176"


def record(path, payload):
    if path.name == "registration.json":
        notes = payload["design"].split(" Same native 960 train maps only. ", 1)
        assert len(notes) == 2 and "phase 170" in notes[0]
        payload = dict(payload, wrapper=digest(Path(__file__)),
                       design="Frozen GRPO network from phase 176 after the first budget of 1024 commands. "
                              "Same native 960 train maps only. " + notes[1])
    return course.register(path, payload)


def context():
    return patch.multiple(base, OUT=OUT, PARENTS=PARENTS, TAGS=TAGS, TRIAL=TRIAL,
                          course=SimpleNamespace(register=record))


def source(tag):
    assert tag in TAGS
    with context():
        return base.source(tag)


def verified(tag):
    assert tag in TAGS
    assert read(OUT/tag/"registration.json")["wrapper"] == digest(Path(__file__))
    with context():
        return base.verified(tag)


def main(tag):
    assert tag in TAGS
    rec = read(PARENTS[tag]/"dev-native-cpu-replay.json")
    assert rec["dev"] == 49 and rec["all_records_equal"] and rec["weights"] == digest(PARENTS[tag]/"weights.pt")
    if (HERE/"verified-target.json").exists():
        return
    with context():
        base.main(tag)
    if (OUT/tag/"result.json").exists():
        verified(tag)


if __name__ == "__main__":
    assert sys.argv[1:] and all(k in TAGS for k in sys.argv[1:])
    for tag in sys.argv[1:]:
        main(tag)
