"""Сверить точное повторение учебных лент со свободными финишами на тех же картах."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from choice39_route_support import OUT as BANK
from frontier_data import FOLDER
from leader39_own_choices import OUT as SOURCE
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from route39_support_training import ARMS, OUT as MODELS
from train_policy_drift import network

OUT = HERE/"route39-free"


def measure(arm, root, tasks, source, support):
    actor = network(root/"weights.pt")
    dest = OUT/arm
    point = read(MODELS/arm/"point-2048.json")
    assert point["agreement"]["weights"] == digest(root/"weights.pt")
    stats = defaultdict(Counter)
    receipts = {}
    for i in range(0, len(tasks), 20):
        if (HERE/"verified-target.json").exists():
            return
        batch = tasks[i:i+20]
        path = dest/f"{i:04d}.json"
        if not path.exists():
            course.register(path, rides(actor, batch, 0., SEED))
        receipts[path.name] = digest(path)
        for row, tape in zip(batch, read(path), strict=True):
            tid = row["task_id"]
            orig = SOURCE/"cases"/(tid+".json")
            assert digest(orig) == source["cases"][tid]
            previous = read(orig)["base"]
            assert previous["name"] == row["name"] == tape["name"]
            stats["all"].update(maps=1, wins=tape["success"], original=previous["success"],
                                gains=tape["success"] and not previous["success"],
                                losses=previous["success"] and not tape["success"], commands=tape["steps"])
            info = support["parents"].get(tid)
            if info is None or not info["compatible"]:
                stats["other"].update(maps=1, wins=tape["success"])
                continue
            receipt = BANK/"shards"/(tid+".json")
            assert digest(receipt) == support["files"][tid]
            target = read(receipt)
            t = target["at"]
            expected = target["commands"]
            actions = tape["commands"]
            same = expected == actions
            kind = info["kind"]
            c = stats[kind]
            c.update(maps=1, wins=tape["success"], exact=same, other_path=tape["success"] and not same)
            if same:
                assert tape["success"]
            if t is not None:
                assert actions[:t] != expected[:t] or len(actions) > t
                match = actions.startswith(expected[:t])
                correct = actions.startswith(expected[:t+1])
                c.update(earlier_change=not match, wrong_turn=match and not correct,
                         followed_turn=correct, later_change=correct and not same,
                         won_after_turn=correct and tape["success"], won_otherwise=not correct and tape["success"])
    assert stats["all"]["maps"] == 960 and stats["all"]["original"] == 301
    assert stats["preserved"]["exact"] == point["agreement"]["original_exact"]
    assert stats["rescued"]["exact"] == point["agreement"]["rescue_exact"]
    result = dict(weights=point["agreement"]["weights"], dev=point["dev"], counts=stats, files=receipts)
    course.register(dest/"report.json", result)
    print(arm, dict(stats["all"]), dict(stats["rescued"]), flush=True)
    return stats


def main():
    torch.set_num_threads(1)
    spec = dict(code=digest(Path(__file__)), parents=digest(BANK/"result.json"),
                original=digest(SOURCE/"result.json"), native=digest(FOLDER/"train.json"),
                models=digest(MODELS/"registration.json"), arms=ARMS, step=2048, design=(
        "Evaluate all four terminal preparatory snapshots greedily in native physics on the original "
        "960 training geometries from A. Contrast exact agreement with a known successful tape versus "
        "actual completion by another path. For the 133 repairs split first divergence before, at and "
        "after the one helpful action. Verify exact teacher-forced counts against CPU free rides. "
        "No intervention and no effect on nomination."))
    course.register(OUT/"registration.json", spec)
    tasks = read(FOLDER/"train.json")["native"]
    support = read(BANK/"result.json")
    source = read(SOURCE/"result.json")
    results = {}
    for arm in ARMS:
        if not (MODELS/arm/"point-2048.json").exists():
            print("Waiting for frozen input", arm, flush=True)
            return
        folder = MODELS/arm/"models/warm/2048"
        results[arm] = measure(arm, folder, tasks, source, support)
        if (HERE/"verified-target.json").exists():
            return
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"), results=results,
                    reports={a:digest(OUT/a/"report.json") for a in ARMS}))


if __name__ == "__main__":
    main()
