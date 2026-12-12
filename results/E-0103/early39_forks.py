"""Сравнить ранний выбор второго хода по разрыву оценок и по случайному месту на ленте."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random

import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_own_choices import OUT as GREEDY
from protocol import HERE, course, digest, read
from rollout_values import visit
from train_policy_drift import network

OUT = HERE/"early39-forks"
LIMIT = 8


@torch.inference_mode()
def forks(net, row, reference):
    env = course.CourseRide(row)
    states = []
    observed = set()
    for cmd in reference["commands"]:
        view = env.view()
        if view in observed:
            break
        observed.add(view)
        states.append(view)
        done = env.step(int(cmd))[1]
        if done or not env.env.moved:
            break
    cache = {}
    visit(net, cache, states)
    options = []
    for t, view in enumerate(states):
        best, logp = cache[view]
        assert int(reference["commands"][t]) == best
        second = max((i for i in range(8) if i != best), key=logp.__getitem__)
        options.append((logp[best] - logp[second], t, second))
    n = min(len(options), LIMIT)
    close = [t for gap, t, action in sorted(options)[:n]]
    rng = random.Random("E103/early39/" + row["task_id"])
    control = rng.sample(range(len(options)), n)
    chosen = sorted(set(close + control))
    actual = course.CourseRide(row)
    branches = {}
    live = []
    for t in range(max(chosen)+1):
        assert actual.view() == states[t]
        if t in chosen:
            branches[t] = deepcopy(actual)
            if not branches[t].step(options[t][2])[1]:
                live.append(t)
        actual.step(int(reference["commands"][t]))
    while live:
        views = [branches[t].view() for t in live]
        visit(net, cache, views)
        live = [t for t, view in zip(live, views, strict=True) if not branches[t].step(cache[view][0])[1]]
    trials = {}
    for t, env in branches.items():
        record = env.record()
        assert record["commands"][:t] == reference["commands"][:t]
        assert record["commands"][t] != reference["commands"][t]
        trials[str(t)] = dict(gap=options[t][0], action=options[t][2], record=record)
    return dict(task=row["task_id"], positions=len(states), close=close, control=control, trials=trials)


def main():
    torch.set_num_threads(1)
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    previous = read(GREEDY/"result.json")
    assert set(previous["cases"]) == tasks.keys()
    assert read(HERE/"irreversible39/result.json")["explore_before_stall"]
    families = sorted({row["family"] for row in tasks.values()})
    pilot = []
    for family in families:
        parents = sorted(t for t, row in tasks.items() if row["family"] == family)
        pilot.extend(random.Random("E103/early39/" + family).sample(parents, 12))
    panels = {"pilot":pilot, "confirmation":sorted(tasks.keys() - set(pilot))}
    assert len(pilot) == 120 and len(panels["confirmation"]) == 840
    spec = dict(code=digest(Path(__file__)), previous=digest(GREEDY/"result.json"),
                scorer=digest(HERE/"rollout_values.py"), weights=digest(LEADER/"weights.pt"),
                train=digest(FOLDER/"train.json"), panels=panels, cap=LIMIT, design=(
        "Use the frozen online39 greedy native training tape up to and including the first bump, "
        "or strictly before the first full repeated view, or to termination, whichever comes first. "
        "Try the runner-up action at up to eight distinct positions with the smallest top-two gap "
        "versus the same count of uniformly chosen positions without replacement. Both arms include "
        "the first decision when selected. Keep each actual blind prefix, change exactly one action, "
        "then drive the same frozen greedy actor until native termination. Execute duplicate paired "
        "counterfactuals once. Track lost wins, gains and overlap with earlier sampled rescues. "
        "Proceed beyond the first twelve maps per family if either arm repairs >=10 native failures "
        "there. Consider extending the train preparation if confirmation adds >=25 newly recoverable "
        "parents beyond earlier sampled repairs across >=4 families. A comparison of exploration "
        "strategies, not a way to drive at evaluation. No reachability values or positions used."))
    course.register(OUT/"registration.json", spec)
    net = network(LEADER/"weights.pt")
    already = set(previous["parents"]["helpful"])
    totals = {}
    files = {}
    for panel, ids in panels.items():
        counts = Counter()
        new = Counter()
        for tid in ids:
            if (HERE/"verified-target.json").exists():
                return
            src = GREEDY/"cases"/(tid+".json")
            assert digest(src) == previous["cases"][tid] and "train" in tasks[tid]["name"]
            ref = read(src)["base"]
            dest = OUT/"cases"/(tid+".json")
            if not dest.exists():
                course.register(dest, forks(net, tasks[tid], ref))
            data = read(dest)
            assert data["task"] == tid and len(data["close"]) == len(data["control"])
            files[tid] = digest(dest)
            trials = data["trials"]
            counts.update(maps=1, greedy=ref["success"], distinct_trials=len(trials),
                          actual_suffixes=sum(q["record"]["steps"]-int(t) for t,q in trials.items()))
            wins = {}
            for arm in ("close", "control"):
                subset = [trials[str(t)]["record"] for t in data[arm]]
                wins[arm] = any(q["success"] for q in subset)
                counts[arm+"_draws"] += len(subset)
                counts[arm+"_steps"] += sum(q["steps"] for q in subset)
                counts[arm+"_wins"] += sum(q["success"] for q in subset)
                counts[arm+"_rescued"] += int(not ref["success"] and wins[arm])
                counts[arm+"_harmed"] += int(ref["success"] and any(not q["success"] for q in subset))
            if not ref["success"]:
                counts["close_only"] += int(wins["close"] and not wins["control"])
                counts["control_only"] += int(wins["control"] and not wins["close"])
                if any(wins.values()) and tid not in already:
                    new[tasks[tid]["family"]] += 1
        totals[panel] = dict(counts=counts, additional=new)
        course.register(OUT/(panel+".json"), totals[panel])
        print(panel, dict(counts), "additional", dict(new), flush=True)
        if panel == "pilot" and max(counts["close_rescued"], counts["control_rescued"]) < 10:
            break
    eligible = "confirmation" in totals and sum(new.values()) >= 25 and len(new) >= 4
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"),
                    panels=totals, cases=files, eligible=eligible))


if __name__ == "__main__":
    main()
