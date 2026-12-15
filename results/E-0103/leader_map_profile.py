"""Сравнить состав трёх разрешённых банков и перенос одного проверенного снимка по семействам."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch

from frontier_data import FOLDER
from geodesic_risk import shortest_routes
from leader_frontier import ACTOR, OUT as CAL
from policy_impl import Navigator
from protocol import DEV, HERE, course, digest, read
from teacher_fork_probe import drive

OUT = HERE / "leader-map-profile"


def describe(row, record):
    family = row["family"]
    h, w = len(row["grid"]), len(row["grid"][0])
    assert (h, w) == (record["h"], record["w"]) and record["name"] == row["name"]
    pair = [course.locate(row["grid"], s) for s in "AB"]
    direct = max(abs(a-b) for a, b in zip(*pair))
    return dict(family=family, success=int(record["success"]), steps=record["steps"], bumps=record["bumps"],
                cells=h*w, distance=record["shortest"], straight=direct,
                detour_ratio=round(record["shortest"]/direct, 3), fuel=row["fuel"], health=row["health"],
                service=shortest_routes(row))


def main():
    torch.set_num_threads(1)
    train = read(FOLDER / "train.json")["native"]
    held = read(FOLDER / "probe.json")["native"]
    dev = [course.enriched(r) for r in course.assess_rows("dev")]
    weights = ACTOR / "weights.pt"
    proof = read(ACTOR / "dev-native-cpu-replay.json")
    assert proof["weights"] == digest(weights) and proof["bank"] == digest(DEV)
    sources = {"train":digest(FOLDER/"train.json"), "held":digest(FOLDER/"probe.json"), "dev":digest(DEV)}
    course.register(OUT/"registration.json", dict(sources=sources, weights=proof["weights"], script=digest(Path(__file__)),
        design="Compare aggregate native size, feasible route length, service difficulty and finish rate of the same single-policy checkpoint. Report all ten families and the total, including the 40 held training geometries. Diagnostic only; no individual dev routes or labels for the learner."))
    assert (len(train), len(held), len(dev)) == (960, 40, 100)
    records = {r["name"]:r for r in read(ACTOR / "dev/rides.json")}
    calibration = read(CAL / "calibration-result.json")
    for tid, tag in calibration["labels"].items():
        file = CAL / "calibration" / (tid+".json")
        assert tag["tape"] == digest(file)
        r = read(file)["greedy"]
        records[r["name"]] = r
    heldfile = OUT / "held-native-rides.json"
    if not heldfile.exists():
        net = Navigator().eval()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state"])
        course.register(heldfile, [drive(net, course.CourseRide(r), {})[1] for r in held])
    records.update({r["name"]:r for r in read(heldfile)})
    assert len(records) == 1100
    stats = {}
    for label, rows in (("train", train), ("held", held), ("dev", dev)):
        grouped = defaultdict(list)
        for r in rows:
            data = describe(r, records[r["name"]])
            grouped[r["family"]].append(data)
            grouped["all"].append(data)
        stats[label] = {}
        for family, group in grouped.items():
            groups = Counter(d["service"] for d in group)
            wins = Counter(d["service"] for d in group if d["success"])
            stats[label][family] = dict(n=len(group), wins=sum(d["success"] for d in group),
                bumps=sum(d["bumps"] for d in group), commands=sum(d["steps"] for d in group),
                service_counts=groups, service_wins=wins,
                ranges={k:[min(v), median(v), max(v)] for k in ("cells","distance","straight","detour_ratio","fuel","health")
                        for v in [[d[k] for d in group]]})
    assert stats["train"]["all"]["wins"] == calibration["totals"]["greedy"]
    assert stats["dev"]["all"]["wins"] == proof["dev"]
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"), held=digest(heldfile),
                    calibration=digest(CAL/"calibration-result.json"), dev_tape=proof["tape"], stats=stats))
    for family in sorted(stats["dev"]):
        print(family, [(k, v[family]["wins"], v[family]["n"], v[family]["ranges"]["distance"][1],
                        v[family]["ranges"]["cells"][1]) for k, v in stats.items()], flush=True)


if __name__ == "__main__":
    main()
