"""Измерить перенос на ранние развилки учебных карт до использования новых меток."""
from collections import Counter
from pathlib import Path
import sys

import torch

from choice39_attribution import OUT as FREE
from early39_forks import OUT as FORKS
from frontier_data import FOLDER
from leader39_choice_pack import OUT as PRIOR
from leader39_own_choices import OUT as ORIGINAL
from policy_impl import batch, encode
from protocol import HERE, course, digest, read
from train_policy_drift import network

OUT = HERE/"early39-transfer-check"


def register():
    points = read(FREE/"registration.json")["points"]
    spec = dict(code=digest(Path(__file__)), previous=digest(PRIOR/"data.json"),
                trials=digest(FORKS/"registration.json"), actors=digest(FREE/"registration.json"),
                native=digest(FOLDER/"train.json"), points=points, design=(
        "Exclude all 301 parents with an explicit original choice correction or preservation target. "
        "Only on the remaining original train geometries, pick one outcome-changing top-two pair "
        "per parent from the union of both early trial arms. Prefer the smallest gap, then earliest. "
        "Freeze selection before inspecting student responses. Count how often each previously "
        "frozen student picks the winning action at the identical observation, retains the exact "
        "source prefix, and finishes when driving independently. Compare native and augmented "
        "margin targets with the matching prior, plus hard targets. This is generalization to "
        "untrained decisions, not to entirely unseen maps. Report pilot and confirmation separately. "
        "The original 40 held, dev and stage are excluded. Results are diagnostic only."))
    course.register(OUT/"registration.json", spec)
    return spec


def select():
    archive = read(FORKS/"result.json")
    assert archive["registration"] == digest(FORKS/"registration.json")
    earlier = {c["task"] for c in read(PRIOR/"data.json")["parents"]}
    sources = read(ORIGINAL/"result.json")["cases"]
    panels = read(FORKS/"registration.json")["panels"]
    selected = {}
    for panel, ids in panels.items():
        for tid in ids:
            if tid in earlier or tid not in archive["cases"]:
                continue
            path = FORKS/"cases"/(tid+".json")
            ref = ORIGINAL/"cases"/(tid+".json")
            assert digest(path) == archive["cases"][tid] and digest(ref) == sources[tid]
            base = read(ref)["base"]
            choices = [(q["gap"], int(t), q["action"]) for t, q in read(path)["trials"].items()
                       if q["record"]["success"] != base["success"]]
            if choices:
                gap, step, alt = min(choices)
                winner = int(base["commands"][step]) if base["success"] else alt
                selected[tid] = dict(panel=panel, prefix=base["commands"][:step], step=step,
                                     winner=winner, helpful=not base["success"], gap=gap)
    assert not earlier.intersection(selected)
    course.register(OUT/"selection.json", dict(sources=digest(FORKS/"result.json"), entries=selected))
    return selected


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    spec = register()
    selected = select()
    done = read(FREE/"result.json")
    rows = read(FOLDER/"train.json")["native"]
    states, tasks = [], []
    for row in rows:
        tid = row["task_id"]
        if tid in selected:
            ride = course.CourseRide(row)
            for cmd in selected[tid]["prefix"]:
                assert not ride.step(int(cmd))[1]
            states.append(encode(ride.view()))
            tasks.append(tid)
    assert len(tasks) == len(selected)
    scores = {}
    for arm, step in spec["points"]:
        if (HERE/"verified-target.json").exists():
            return
        label = f"{arm}-{step}"
        folder = FREE/label
        assert digest(folder/"report.json") == done["points"][label]
        report = read(folder/"report.json")
        weights = PRIOR/arm/"models/warm"/str(step)/"weights.pt"
        assert digest(weights) == report["weights"]
        actor = network(weights)
        actions = torch.cat([actor(*batch(states[i:i+32], "cpu")).argmax(1)
                             for i in range(0, len(states), 32)]).tolist()
        decisions = dict(zip(tasks, actions, strict=True))
        result = {}
        for start in range(0, len(rows), 20):
            rel = f"free/{start:04d}.json"
            assert digest(folder/rel) == report["files"][rel]
            for row, tape in zip(rows[start:start+20], read(folder/rel), strict=True):
                tid = row["task_id"]
                if tid not in selected:
                    continue
                q = selected[tid]
                assert row["name"] == tape["name"]
                same = tape["commands"].startswith(q["prefix"])
                if same:
                    assert int(tape["commands"][q["step"]]) == decisions[tid]
                kind = "helpful" if q["helpful"] else "protective"
                counts = result.setdefault(q["panel"]+"-"+kind, Counter())
                chosen = decisions[tid] == q["winner"]
                counts.update(n=1, correct=chosen, same_prefix=same, free_win=tape["success"],
                              reached_and_correct=same and chosen,
                              via_winner=same and chosen and tape["success"])
        scores[label] = result
        print(label, dict(result.get("confirmation-helpful", {})), flush=True)
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"),
                    selection=digest(OUT/"selection.json"), free=digest(FREE/"result.json"), scores=scores))


if __name__ == "__main__":
    if sys.argv[1:] == ["--register"]:
        register()
    else:
        main()
