"""Покрытие исходных учебных геометрий настоящими финишами замороженного архива опыта."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from frontier_data import FOLDER
from protocol import HERE, course, digest, read

OUT = HERE/"native-exposure"


def main():
    source = OUT/"snapshot-list.json"
    expected = read(OUT/"through-registered.json")
    assert expected["index"] == digest(source)
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    reg = dict(index=digest(source), exposure=digest(OUT/"through-registered.json"),
               train=digest(FOLDER/"train.json"), code=digest(Path(__file__)),
               rule="Include all valid native-goal journeys already collected in fixed 84-branch inventory. Count only exact matching training task IDs. Deduplicate winning action strings within task across all snapshots. Retain one minimum-step native win per solved task, tie by command string then tape order. Do not select or inspect dev rides.")
    reg["prior_attempt"] = digest(OUT/"success-registration.json")
    reg["repair"] = "Source tape ordinal has its own field, separate from the native simulator group in each record. Prior attempt stopped before producing an inventory."
    course.register(OUT/"success-registration-v2.json", reg)
    seen = defaultdict(set)
    attempts, wins = Counter(), Counter()
    shortest = {}
    for spec in read(source)["cutoffs"]:
        summary = HERE/spec["summary"]
        assert digest(summary) == spec["sha"]
        point = read(summary)
        branch = summary.parent.parent
        prefix = sha256()
        with (branch/"groups.jsonl").open("rb") as stream:
            for i in range(1, point["groups"]+1):
                line = stream.readline()
                prefix.update(line)
                g = json.loads(line)
                assert i == g["group"]
                task = g["task"]
                if task not in tasks:
                    continue
                assert all(r["name"]==tasks[task]["name"] for r in g["rides"])
                for j, r in enumerate(g["rides"]):
                    attempts[task] += 1
                    if not r["success"]:
                        continue
                    assert r["status"]=="SUCCESS" and 0 < r["actual_return"] <= 1
                    wins[task] += 1
                    tape = r["commands"]
                    assert len(tape)==r["steps"] and all(c in "01234567" for c in tape)
                    seen[task].add(tape)
                    old = shortest.get(task)
                    if old is None or (len(tape),tape)<(old["steps"],old["commands"]):
                        shortest[task] = dict(source_branch=branch.name, source_group=i, source_ride=j, **r)
        assert prefix.hexdigest()==expected["branches"][branch.name]["tape_prefix"]
    assert len(attempts)==len(tasks)==960
    counts = defaultdict(Counter)
    for task, row in tasks.items():
        if task in shortest:
            best = shortest[task]
            trip = course.CourseRide(row)
            for i, a in enumerate(best["commands"],1):
                assert trip.step(int(a))[1]==(i==best["steps"])
            actual = trip.record()
            assert all(best[k]==v for k,v in actual.items()) and actual["success"]
        for key in ("all", row["family"]):
            c = counts[key]
            c.update(tasks=1, attempts=attempts[task], wins=wins[task], ever_won=int(task in shortest),
                     unique_winning_tapes=len(seen[task]), two_distinct=int(len(seen[task])>=2),
                     replayed_best_steps=shortest.get(task,{}).get("steps",0))
    result = dict(registration=digest(OUT/"success-registration-v2.json"), counts=counts, best=shortest,
                  median_attempts=median(attempts.values()),median_attempts_never_won=median(attempts[t] for t in tasks if t not in shortest))
    course.register(OUT/"success-inventory.json", result)
    print(dict(counts["all"]), "median attempts", result["median_attempts"], "never won", result["median_attempts_never_won"], flush=True)


if __name__=="__main__":
    main()
