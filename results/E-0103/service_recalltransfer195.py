"""Фаза 195. Сохранились ли удачные пробы при жадной политике на тех же учебных картах?"""
from collections import Counter
import json
from pathlib import Path
import sys
import torch

from protocol import HERE, SEED, read, course, digest
from retry_candidates import rides
from service_radial47 import policy
from service_recall49 import OUT as RUN, WEIGHTS, STEPS, SEEDS, PARAMS, LESSONS, Lesson, roles
from service_requiredtransfer194 import verify_tape
from frontier_data import FOLDER

OUT = HERE / "recall-transfer195"


def register():
    reg = read(RUN/"registration.json")
    assert reg["train"] == digest(FOLDER/"train.json") and reg["driver"] == digest(HERE/"service_recall49.py")
    assert reg["weights"] == {k: digest(f/"weights.pt") for k, f in WEIGHTS.items()}
    assert reg["selection"] == digest(RUN/"selection.json")
    assert read(RUN/"complete.json")["registration"] == digest(RUN/"registration.json")
    course.register(OUT/"registration.json", dict(code=digest(Path(__file__)), course=reg["train"],
        training=digest(RUN/"registration.json"), selection=reg["selection"], complete=digest(RUN/"complete.json"),
        collect=digest(HERE/"retry_candidates.py"), replay=digest(HERE/"service_requiredtransfer194.py"),
        budget=STEPS[-1], parents=reg["weights"], device="cpu",
        design="Frozen parents and final policies of phase 195 on the native train bank only. "
               "Same diagnostic subset across all lessons of the same parent: own losses vs 144, random "
               "shared failures used by the control, new wins and the union of shown retained wins. "
               "Replay all physically sampled commands. Report training hits, greedy recovery after RL "
               "and regressions separately by category. No gradient updates or dev runs."))


def sample(case, bank, choices):
    folder = HERE/"runs"/f'grpo-g4-{case["origin"]}-s{case["seed"]}-recall49'
    path = folder / str(case["budget"])
    summary = read(path/"summary.json")
    cfg = summary["config"]
    assert cfg["source_weights"] == digest(WEIGHTS[case["parent"]]/"weights.pt")
    assert cfg["selection"] == digest(RUN/"selection.json") and cfg["group"] == 4
    assert all(case[k] == summary[k] for k in ("dev", "weights", "commands", "updates"))
    assert all(case[k] == cfg[k] for k in ("parent", "lesson", "seed", "origin", "budget"))
    groups = (folder/"groups.jsonl").read_bytes().splitlines()
    assert len(groups) == summary["groups"]
    deck = Lesson(None, case["seed"])
    deck.begin_block(cfg)
    shown, hits = set(), set()
    totals = {k: Counter() for k in choices}
    for i, line in enumerate(groups, 1):
        g = json.loads(line)
        task, kind = deck.next()
        assert g["task"] == task and g["kind"] == kind and task in choices[kind]
        assert g["accepted"] and len(g["rides"]) == 4 and g["group"] == i
        assert g["wins"] == sum(t["success"] for t in g["rides"])
        shown.add(task)
        if g["wins"]:
            hits.add(task)
        for t in g["rides"]:
            assert t["name"] == bank[task]["name"]
            verify_tape(bank[task], t)
            totals[kind].update(n=1, wins=t["success"], reward=t["actual_return"], commands=t["steps"])
    assert sum(v["commands"] for v in totals.values()) == case["commands"]
    return path, shown, hits, totals


def measure(path, weights, rows, out):
    assert digest(path/"weights.pt") == weights
    if not out.exists():
        net = policy(path/"weights.pt", "cpu")
        observed = rides(net, rows, 0., SEED)
        course.register(out, dict(weights=weights, records={v["task_id"]: t for v,t in zip(rows, observed, strict=True)}))
    table = read(out)
    assert table["weights"] == weights
    records = table["records"]
    assert len(records) == len(rows)
    for row in rows:
        rec = records[row["task_id"]]
        assert rec["name"] == row["name"] and "train" in rec["name"]
        verify_tape(row, rec)
    return records


def stats(keys, shown, hits, before, after):
    wins = {t for t in keys if after[t]["success"]}
    plus = {t for t in wins if not before[t]["success"]}
    minus = {t for t in keys - wins if before[t]["success"]}
    return dict(n=len(keys), shown=len(keys & shown), sampled=len(keys & hits), after=len(wins),
                plus=len(plus), minus=len(minus), sampled_kept=len(plus & hits), shown_gained=len(plus & shown),
                shown_lost=len(minus & shown), changed=sum(before[t]["commands"] != after[t]["commands"] for t in keys))


@torch.inference_mode()
def main(check):
    torch.set_num_threads(1)
    register()
    bank = {v["task_id"]: v for v in read(FOLDER/"train.json")["native"]}
    assert len(bank) == 960 and all("train" in v["name"] for v in bank.values())
    selection = roles()
    assert read(RUN/"selection.json") == selection
    complete = read(RUN/"complete.json")
    cases = [v for v in complete["outcomes"] + complete["repeat"] if v["budget"] == STEPS[-1]]
    keys = {(x["parent"], x["lesson"], x["seed"], x["arm"]) for x in cases}
    assert len(keys) == len(cases) == 36 and keys == {
        (a,b,c,d) for a in WEIGHTS for b in LESSONS for c in SEEDS for d in PARAMS}
    samples = []
    for actor, origin in WEIGHTS.items():
        choices = {k: set(selection[actor][k]) for k in ("old", "random", "both", "new")}
        branch = [(p, *sample(p, bank, choices)) for p in cases if p["parent"] == actor]
        seen = set().union(*(s for _,_,s,_,_ in branch))
        choices["both"] &= seen
        selected = set().union(*choices.values())
        assert seen <= selected and len(selected) == sum(map(len, choices.values()))
        rows = [v for t, v in bank.items() if t in selected]
        src = OUT/f"{actor}.json"
        before = measure(origin, read(OUT/"registration.json")["parents"][actor], rows, src)
        for k, tasks in choices.items():
            assert all(bool(before[t]["success"]) == (k in ("both", "new")) for t in tasks)
        print(actor, {k: len(v) for k,v in choices.items()}, flush=True)
        if check:
            continue
        for p, path, shown, hits, totals in branch:
            if (HERE/"verified-target.json").exists():
                return
            target = OUT / f"{path.parent.name}.json"
            after = measure(path, p["weights"], rows, target)
            samples.append(dict(actor=actor, seed=p["seed"], arm=p["arm"], lesson=p["lesson"],
                commands=p["commands"], weights=p["weights"], source=digest(path/"summary.json"),
                groups=digest(path.parent/"groups.jsonl"), initial=digest(src), final=digest(target),
                sampled=totals, outcomes={k: stats(tasks, shown, hits, before, after) for k,tasks in choices.items()}))
    if not check:
        total = sum(v["commands"] for v in samples)
        assert total == 311632 and len(samples) == 36
        n = sum(z["n"] for x in samples for z in x["outcomes"].values())
        course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"),
            commands=total, controls=n//12, greedy_rides=n, samples=samples))
        print("Checked", n, "greedy train rides and", total, "sampled commands")


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--check"])
    main(bool(sys.argv[1:]))
