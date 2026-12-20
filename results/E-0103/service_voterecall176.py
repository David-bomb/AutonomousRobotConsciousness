"""Повтор отбора одной точки решения на одинаковых потерях, исходные сети фазы 176."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from protocol import HERE, course, digest
from service_post176 import PARENTS, verified
import service_voteviews176 as cached
import service_voterecall49 as base

OUT = HERE/"voterecall176"
PREVIOUS = "voterecall49"
DATA = HERE/"group-retention201/first-choice"
SOURCES = {k:("voteviews176/" if k in cached.KEYS else "post176/")+k for k in PARENTS}


def bank(key):
    if key in cached.KEYS:
        return cached.bank(key)
    return verified(key)[0]


def register(path,data):
    if path == OUT/"registration.json":
        assert data["driver"] == digest(Path(base.__file__))
        data = dict(data, driver=digest(Path(__file__)), previous_design=digest(HERE/PREVIOUS/"registration.json"),
                    design=data["design"].replace("four original phase 197 networks","three original phase 201 networks")
                                         .replace("four direct parents","three direct parents"))
        assert "197 networks" not in data["design"] and "three direct parents" in data["design"]
    course.register(path,data)


def main():
    with patch.multiple(base, OUT=OUT, PREVIOUS=PREVIOUS, DATA=DATA, WEIGHTS=PARENTS, SOURCES=SOURCES,
                        FILES=(*base.FILES,"service_voterecall49","service_recall176","service_post176","service_voteviews176"),
                        bank=bank, course=SimpleNamespace(register=register)):
        if sys.argv[1:]==["--check"]:
            base.check()
        elif not sys.argv[1:]:
            base.main()
        else:
            raise SystemExit("Use --check or no arguments")


if __name__=="__main__":
    main()
