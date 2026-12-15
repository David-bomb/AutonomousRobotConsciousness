"""Восстановить момент потери достижимости по уже записанным поездкам лидера 39."""
from collections import Counter
from pathlib import Path
from statistics import median

from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_native_track import OUT as TRIPS
from native_first_loss import classify, summarize
from protocol import DEV, HERE, course, digest, read
from service_first_loss import test_reachability

OUT = HERE/"irreversible39"


def inspect(row, record):
    cut = classify(row, record)
    if cut["win"]:
        return cut
    end = cut["step"]
    env = course.CourseRide(row)
    first = {}
    seen = {}
    for step, cmd in enumerate(record["commands"], 1):
        view = env.view()
        if view in seen:
            first.setdefault("repeat", step)
            first.setdefault("loop_start", seen[view])
        seen.setdefault(view, step)
        distances = [x for x in (view.fuel_distance, view.repair_distance) if x is not None]
        if 1 in distances:
            first.setdefault("adjacent", step)
        if any(0 < x <= 3 for x in distances):
            first.setdefault("near", step)
        if step == end:
            cut["at_one"] = 1 in distances
            cut["at_three"] = any(0 < x <= 3 for x in distances)
        env.step(int(cmd))
        if not env.env.moved:
            first.setdefault("bump", step)
        if env.env.refuels or env.env.repairs:
            first.setdefault("service", step)
    assert env.record() == record
    cut["first"] = first
    return cut


def stats(group):
    s = summarize(group)
    failed = [v for v in group if not v["win"]]
    timing = {}
    for event in ("bump", "loop_start", "repeat", "near", "adjacent", "service"):
        counts = Counter()
        for v in failed:
            step = v["first"].get(event)
            if step is None:
                counts["absent"] += 1
            elif step < v["step"]:
                counts["before"] += 1
            elif step == v["step"]:
                counts["same"] += 1
            else:
                counts["after"] += 1
        timing[event] = dict(counts)
    s["timing"] = timing
    s["at_one"] = sum(v["at_one"] for v in failed)
    s["at_three"] = sum(v["at_three"] for v in failed)
    s["before_any_bump_or_repeat"] = sum(all(v["first"].get(k, v["step"]+1) > v["step"]
                                           for k in ("bump", "repeat")) for v in failed)
    s["slack_after_error"] = median(v["terminal_step"] - v["step"] for v in failed) if failed else None
    return s


def main():
    source = read(TRIPS/"result.json")["budgets"]["4096"]
    replay = read(LEADER/"dev-native-cpu-replay.json")
    assert replay["bank"] == digest(DEV) and replay["tape"] == digest(LEADER/"dev/rides.json")
    assert replay["weights"] == digest(LEADER/"weights.pt") and replay["all_records_equal"]
    assert source["frozen"] == digest(LEADER/"summary.json")
    spec = dict(driver=digest(Path(__file__)), previous=digest(HERE/"native_first_loss.py"),
                solver=digest(HERE/"service_first_loss.py"), native=digest(TRIPS/"result.json"),
                train=digest(FOLDER/"train.json"), held=digest(FOLDER/"probe.json"),
                dev=replay["tape"], weights=replay["weights"], design=(
        "Use only existing commands from the same frozen policy. Replay each record in native physics. "
        "Find the first action after which no physical continuation can finish, including service resets. "
        "Locate first collisions and first repeated full BlindView versus that action, first proximity to either "
        "station by the two public distances, and first actual service. Adjacency can include an irrelevant service. "
        "No oracle-derived sample, action or observation may enter any training set. "
        "Consider an earlier exploration trigger on public inputs if at least half the failed train rides "
        "lose feasibility before any collision or repeat. Keep held and dev only for aggregate corroboration."))
    course.register(OUT/"registration.json", spec)
    checks = test_reachability()
    assert checks == 960
    results = {}
    receipts = {}
    for split, data in (("train", "train"), ("held", "probe"), ("dev", None)):
        if data:
            tasks = read(FOLDER/(data+".json"))["native"]
            records = []
            for start in range(0, len(tasks), 20):
                f = f"{split}/{start:04d}.json"
                assert digest(TRIPS/"4096"/f) == source["files"][f]
                records.extend(read(TRIPS/"4096"/f))
        else:
            tasks = [course.enriched(row) for row in course.assess_rows("dev")]
            records = read(LEADER/"dev/rides.json")
        by_name = {v["name"]:v for v in records}
        assert len(tasks) == len(by_name) == len(records) == {"train":960, "held":40, "dev":100}[split]
        assert set(by_name) == {row["name"] for row in tasks}
        cases = {}
        for row in tasks:
            if (HERE/"verified-target.json").exists():
                return
            name = row["name"]
            path = OUT/split/(name+".json")
            if not path.exists():
                course.register(path, inspect(row, by_name[name]))
            cases[name] = read(path)
            receipts[name] = digest(path)
        results[split] = stats(list(cases.values()))
        print(split, results[split], flush=True)
    s = results["train"]
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"),
                    checks=checks, results=results, files=receipts,
                    explore_before_stall=s["before_any_bump_or_repeat"] * 2 >= s["failures"]))


if __name__ == "__main__":
    main()
