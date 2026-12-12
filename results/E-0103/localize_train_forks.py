"""Где успешные учебные поездки впервые расходятся с жадной неудачей на том же старте."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from protocol import HERE, course, digest, read
from retry_candidates import OUT
from frontier_data import FOLDER


def main():
    registration = read(OUT/"registration.json")
    assert registration["train"] == digest(FOLDER/"train.json")
    tasks = {r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    bands = dict((task,band) for band,task in registration["tasks"])
    labels = read(OUT/"candidates.json")["labels"]
    assert set(bands)==set(labels) and all("train" in tasks[t]["name"] for t in labels)
    counts, matched, results = Counter(), {}, []
    inputs = {}
    for path in sorted((OUT/"calibration").glob("batch-*.json")):
        inputs[path.name] = digest(path)
        for item in read(path):
            tid = item["id"]
            assert item["band"] == bands[tid] and tid not in matched
            matched[tid] = item["name"]
            greedy = item["greedy"]
            if greedy["success"]:
                continue
            env = course.CourseRide(tasks[tid])
            events = []
            seen = set()
            first_repeat = None
            first_bump = None
            for i, action in enumerate(greedy["commands"]):
                v = env.view()
                if v in seen and first_repeat is None:
                    first_repeat = i
                seen.add(v)
                env.step(int(action))
                if not env.env.moved and first_bump is None:
                    first_bump = i
                events.append(bool(env.env.moved))
            assert env.record() == greedy
            options = []
            for t in ("0.25","0.5"):
                for ride in item[t]:
                    if ride["status"]!="SUCCESS":
                        continue
                    a, b = greedy["commands"],ride["commands"]
                    diff = next(i for i,(old,new) in enumerate(zip(a,b)) if old!=new)
                    options.append(dict(t=t, index=diff, old=a[diff], new=b[diff], after_repeat=first_repeat is not None and diff>=first_repeat,
                                        at_blocked_action=not events[diff]))
            category = labels[tid]
            assert bool(options) == (category in ("sample_025","only_050"))
            counts["greedy_failures"]+=1
            if first_repeat is not None:
                counts["greedy_repeated_observation"]+=1
            if options:
                counts["sample_recoverable"]+=1
                counts["some_win_after_repeat"]+=any(x["after_repeat"] for x in options)
                counts["greedy_cycled_with_sampled_win"]+=first_repeat is not None
                counts["some_win_at_blocked_action"]+=any(x["at_blocked_action"] for x in options)
                counts["greedy_bumped_with_sampled_win"]+=first_bump is not None
                counts["some_win_after_first_bump"]+=first_bump is not None and any(x["index"]>first_bump for x in options)
            results.append(dict(task=tid,band=bands[tid],greedy_length=len(events),first_repeat=first_repeat,first_bump=first_bump,
                                successes=options))
    assert set(matched)==set(labels) and len(labels)==720
    rows = [r for r in results if r["successes"]]
    report = dict(sources=inputs, train=registration["train"], script=digest(Path(__file__)), totals=counts,
                  median_longest_shared_prefix=median(max(x["index"] for x in r["successes"]) for r in rows),
                  by_band={},cases=results)
    for band in sorted(set(bands.values())):
        cases = [r for r in rows if r["band"]==band]
        report["by_band"][band]=dict(recoverable=len(cases), cycles=sum(r["first_repeat"] is not None for r in cases),
            win_from_cycle=sum(any(x["after_repeat"] for x in r["successes"]) for r in cases),
            win_at_blocked_action=sum(any(x["at_blocked_action"] for x in r["successes"]) for r in cases))
    course.register(OUT/"first-divergence.json", report)
    print(dict(counts), "median_max_prefix",report["median_longest_shared_prefix"], report["by_band"], flush=True)


if __name__=="__main__":
    main()
