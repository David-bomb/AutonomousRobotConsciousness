"""Дистанции до исходной цели на выпущенном учебном банке. Физика и запасы родителя сохранены."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

from protocol import HERE, course, digest, identity, read
from families import collect_bank
sys.path.insert(0,str(HERE.parent/"E-0018/audit"))
from audit_splits import shape
from maze.grid import destination, wave
from maze.interface import Move

BANDS = ("d2", "d4", "d8", "d16", "d32", "native")
FOLDER = HERE/"family-frontier"
SOURCE = HERE.parent/"E-0093/data/train.jsonl"


def register_row(row):
    length = course.CourseRide(row).shortest
    if length is None:
        return None
    return dict(row, task_id=identity(row), feasible_length=length)


def examples(row, ordinal):
    grid = tuple(row["grid"])
    goal = course.locate(grid,"B")
    original = course.locate(grid,"A")
    distance = {p:d for p,d,_ in wave(grid,[goal])}
    by_length = defaultdict(list)
    for p, d in distance.items():
        if 1 <= d <= 32 and grid[p[1]][p[0]] == ".":
            by_length[d].append(p)
    compass = {(m.value[0],m.value[1]):m for m in Move}

    def blocked(p):
        dx, dy = goal[0]-p[0], goal[1]-p[1]
        direction = ((dx>0)-(dx<0), (dy>0)-(dy<0))
        return destination(grid,p,compass[direction]) is None

    for level, outer in enumerate((2,4,8,16,32)):
        lower = 1 if outer==2 else outer//2+1
        cells = [p for d in range(lower,outer+1) for p in by_length[d]]
        rng = random.Random(f"E103/family-frontier/{row['name']}/{outer}")
        rng.shuffle(cells)
        # Balance requests for an obstructed and an unobstructed direct heading.
        want_blocked = (ordinal+level)%2==0
        cells.sort(key=lambda p:blocked(p)!=want_blocked)
        for p in cells[:6]:
            board = [list(line) for line in grid]
            board[original[1]][original[0]] = "."
            board[p[1]][p[0]] = "A"
            variant = dict(row,name=f"{row['name']}-frontier-{outer}",parent=row["name"],
                           shortest=distance[p],grid=["".join(line) for line in board],
                           blocked_heading=blocked(p))
            variant = register_row(variant)
            if variant and lower <= variant["feasible_length"] <= outer:
                assert variant["fuel"]==row["fuel"] and variant["health"]==row["health"]
                yield BANDS[level], variant
                break
    native = register_row(row)
    if native is not None:
        yield "native", native


def prepare():
    raw = collect_bank()
    data = read(HERE/"train-pools.json")
    old_geometry = {shape(r["grid"]) for pool in data.values() for r in pool}
    by_family = defaultdict(list)
    for r in raw:
        by_family[r["family"]].append(r)
    split = {s:{key:[] for key in BANDS} for s in ("train","probe")}
    counts = {s:{key:Counter() for key in BANDS} for s in split}
    parent_shapes = {s:set() for s in split}
    missing = Counter()
    for family, original in sorted(by_family.items()):
        parents = list(original)
        rng = random.Random("E103/frontier-geometry/"+family)
        rng.shuffle(parents)
        probe_ids = {r["geometry"] for r in [r for r in parents if r["geometry"] not in old_geometry][:4]}
        assert len(probe_ids)==4
        for ordinal,row in enumerate(parents):
            side = "probe" if row["geometry"] in probe_ids else "train"
            parent_shapes[side].add(row["geometry"])
            found = set()
            for band, variant in examples(row,ordinal):
                assert shape(variant["grid"])==row["geometry"]
                assert "train" in row["name"] and band not in found
                found.add(band)
                split[side][band].append(variant)
                counts[side][band][family]+=1
            for band in set(BANDS)-found:
                missing[side+"-"+band]+=1
        print(family, flush=True)
    assert len(parent_shapes["train"])==960 and len(parent_shapes["probe"])==40
    assert parent_shapes["train"].isdisjoint(parent_shapes["probe"])
    assert parent_shapes["probe"].isdisjoint(old_geometry)
    for side,banks in split.items():
        assert all(len(counts[side][band])==10 for band in BANDS)
        course.register(FOLDER/(side+".json"),banks)
    course.register(FOLDER/"check.json",dict(source=digest(SOURCE),historical=digest(HERE/"train-pools.json"),
        script=digest(Path(__file__)),train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
        distinct_parents={k:len(v) for k,v in parent_shapes.items()},counts=counts,missing=missing,
        blocked_heading={side:{band:sum(r.get("blocked_heading",False) for r in bank)
                              for band,bank in banks.items() if band!="native"} for side,banks in split.items()}))
    print({side:{name:len(rows) for name,rows in banks.items()} for side,banks in split.items()},flush=True)


if __name__=="__main__":
    prepare()
