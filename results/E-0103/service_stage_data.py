"""Подготовка E-0103. Сервисные уроки и независимые задания той же формы."""
from collections import Counter, defaultdict
from protocol import HERE, course, digest, identity, read
from frontier_data import FOLDER, shape
from service_bridge import inline, side_branch
from maze.grid import wave
from maze.interface import Move

OUT = HERE / "service-stage"
BRIDGE = ("inline", "turn1", "turn2", "turn3", "two")
SIZES = {"4": [20, 40, 80, 160], "5": [20, 40, 80, 180]}


def bank():
    return {**read(HERE/"train-pools.json"), **read(HERE/"service-bridge/train.json"),
            **read(FOLDER/"train.json")}


def direction(row):
    x, y = course.locate(row["grid"], "A")
    gx, gy = course.locate(row["grid"], "B")
    dx, dy = (gx>x)-(gx<x), (gy>y)-(gy<y)
    x1, y1 = course.locate(row["grid"], row["required"][:1] or ("F" if row["group"]==2 else "R"))
    side = dx*(y1-y)-dy*(x1-x)
    return (dx, dy), (side>0)-(side<0), row["shortest"]//5


def nested(rows):
    # Round-robin groups, prefer missing directions, turns and length bands.
    result, counts = [], Counter()
    tags = {x["task_id"]:direction(x) for x in rows}
    for group in range(4):
        pending = [x for x in rows if x["group"] == group]
        ordered = []
        while pending:
            def priority(x):
                tags_x = tags[x["task_id"]]
                return tuple(counts[g,i,v] for i,v in enumerate(tags_x) for g in (group,-1)) + (x["task_id"],)
            x = min(pending, key=priority)
            pending.remove(x)
            ordered.append(x)
            for i,v in enumerate(tags[x["task_id"]]):
                counts[group,i,v] += 1
                counts[-1,i,v] += 1
        result.append(ordered)
    return [x for block in zip(*result, strict=True) for x in block]


def inspect(row, kind):
    grid = tuple(row["grid"])
    assert all(s in "".join(grid) for s in "ABFR")
    assert row["task_id"] == identity(row)
    ride = course.CourseRide(row)
    assert ride.shortest is not None and ride.shortest == row["feasible_length"]
    a, b = [course.locate(grid,s) for s in "AB"]
    shortest = next(d for p,d,_ in wave(grid,[a]) if p==b)
    assert shortest == row["shortest"]
    if row["required"]:
        for s in row["required"]:
            disabled = dict(row, grid=[line.replace(s,".") for line in grid])
            assert course.CourseRide(disabled).shortest is None
        assert (ride.shortest == shortest) if kind=="inline" else (ride.shortest > shortest)
    else:
        disabled = dict(row, grid=[line.replace("F",".").replace("R",".") for line in grid])
        assert course.CourseRide(disabled).shortest == shortest == ride.shortest
    # Certify a legal route with the expected order. Never store teacher commands.
    start = ride.view()
    for symbol in row["required"] + "B":
        goal = course.locate(grid, symbol)
        while ride.env.position != goal:
            move = next(m for p,d,m in wave(grid,[ride.env.position]) if p==goal)
            ride.step(tuple(Move).index(move))
    rec = ride.record()
    assert rec["success"] and rec["services"] == row["required"] and rec["steps"] == ride.shortest
    return start


def probes():
    result = {k:[] for k in BRIDGE}
    for row in course.bank("stage"):
        if row["stage"] not in (4,5) or not row["required"]:
            continue
        for kind in BRIDGE:
            if kind=="inline":
                example = inline(row,row["required"][0])
            else:
                example = side_branch(row,3 if kind=="two" else int(kind[-1]))
            if not example or (len(example["required"])==2) != (kind=="two"):
                continue
            if example["required"][0]!=row["required"][0]:
                continue
            assert shape(example["grid"]) == shape(row["grid"])
            result[kind].append(dict(example,task_id=identity(example),feasible_length=course.CourseRide(example).shortest))
    return result


def prepare():
    data = bank()
    check = read(HERE/"service-bridge/check.json")
    assert digest(HERE/"train-pools.json") == check["source"] == read(HERE/"registration.json")["train"]
    assert check["train"] == digest(HERE/"service-bridge/train.json")
    held = probes()
    stage = course.bank("stage")
    exclude = {shape(x["grid"]) for x in stage + course.assess_rows("dev") + read(FOLDER/"probe.json")["native"]}
    shapes, tasks, choices = set(), set(), defaultdict(set)
    counts, ids, bands = {}, {}, {}
    for k in (*BRIDGE, "4", "5"):
        for x in data[k]:
            assert "train" in x["name"]
            shapes.add(shape(x["grid"]))
            tasks.add(x["task_id"])
            view = inspect(x,k)
            choices[view].add(x["required"])
        if k in BRIDGE:
            assert held[k]
            for x in held[k]:
                assert "stage" in x["name"] and shape(x["grid"]) in exclude
                inspect(x,k)
        else:
            deck = nested(data[k])
            ids[k] = [x["task_id"] for x in deck]
            for n in SIZES[k]:
                sample = deck[:n]
                assert Counter(x["group"] for x in sample) == {i:n//4 for i in range(4)}
                assert len(set(direction(x)[0] for x in sample)) == 4
                bands[k+"-"+str(n)] = dict(groups=[n//4]*4, directions=dict(Counter(str(direction(x)[0]) for x in sample)),
                    side=dict(Counter(str(direction(x)[1]) for x in sample)), lengths=dict(Counter(str(direction(x)[2]*5) for x in sample)))
        counts[k] = len(data[k])
    assert shapes.isdisjoint(exclude)
    conflicts = sum(len(v)>1 for v in choices.values())
    if conflicts:
        raise ValueError(f"{conflicts} conflicting initial BlindViews; isolate before release")
    for group in ("1","2","3","4","5","d2","d4","d8","d16","d32","native"):
        assert not {shape(x["grid"]) for x in data[group]} & exclude
    return dict(counts=counts, unique_tasks=len(tasks), distinct_shapes=len(shapes),
        excluded_overlap=0, conflicting_initial_views=conflicts, initial_views=len(choices),
        nested=ids, bands=bands, held={k:len(v) for k,v in held.items()}), held


if __name__ == "__main__":
    report, held = prepare()
    course.register(OUT/"data.json", report)
    course.register(OUT/"probes.json", held)
    print(report["counts"],report["held"],report["distinct_shapes"])
