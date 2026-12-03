"""Миниатюрный вымышленный уровень, проверка архивной физики и обнаружения повреждения."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json

import evaluate as ev
from audit import encode, geom, physical_sanity, sha


class East:
    def __init__(self, _):
        self.previous = (None,None)

    def scores(self, view):
        self.previous = view.fuel_distance, view.repair_distance
        return [-float("inf"),2,1,-1,0,0,0,0]


def run():
    ev.loader, ev.weights = East, b"synthetic"
    fake = dict(name="toy",tier="fixture",fuel=3,health=1,grid=["A.RFB"])
    fake["geometry"] = geom(fake["grid"])
    with TemporaryDirectory() as directory:
        p = Path(directory)
        (p/"fixture").mkdir()
        result = ev.drive((fake,"fixture",p,sha(b"fixture")))
        assert result["final"] == dict(outcome="SUCCESS",steps=4,repairs=1,refuels=1,final=[99,99],final_position=[4,0])
        assert result["labels"]["first_repair"] == 2 and result["labels"]["first_refuel"] == 3
        path = p/"fixture/toy.jsonl.gz"
        lines = gzip.decompress(path.read_bytes()).splitlines()
        wrong = json.loads(lines[2])
        wrong[9][0] = 20
        lines[2] = encode(wrong)
        with gzip.open(path, "wb") as f:
            f.write(b"\n".join(lines))
        try:
            ev.check_trace(fake, path)
        except ValueError:
            print("Обнаружена подмена оценки.")
        else:
            raise ValueError("Поврежденный журнал прошёл проверку")
    print(f"Проверены {physical_sanity()} ручных границ и один полный синтетический эпизод.")


if __name__ == "__main__":
    run()
