"""Проверить вклад разведанной области в оценку полезности разворота на сохранённых префиксах."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from observed_reversal_student import OUT as BANK
from policy_impl import CODES, MOVES, Navigator, batch, encode
from protocol import HERE, course, digest, read
from reversal_ranking import OUT as RANKING, area

OUT = HERE / "reversal-memory"
RADII = {"full": None, "radius7": 7, "radius1": 1}


def crop(state, radius):
    grid, geometry, local = state
    if radius is None:
        return state
    x, y = geometry[:2]
    yy, xx = np.ogrid[:grid.shape[0], :grid.shape[1]]
    outside = np.maximum(abs(xx - x), abs(yy - y)) > radius
    known_landmarks = (grid == CODES[ord("A")]) | (grid == CODES[ord("B")])
    modified = grid.copy()
    modified[outside & ~known_landmarks] = CODES[ord("?")]
    return modified, geometry, local


def matched_auc(points, keys):
    groups = defaultdict(list)
    for r in points:
        groups[tuple(r[k] for k in keys)].append(r)
    numerator = denominator = pairs = covered = 0
    parents = set()
    for group in groups.values():
        draws = area(group)
        if draws is None:
            continue
        weight = len({r["task"] for r in group if r["reverse_wins"]}) * len({
            r["task"] for r in group if not r["reverse_wins"]})
        numerator += draws["per_parent"] * weight
        denominator += weight
        pairs += draws["pairs"]
        covered += len(group)
        parents.update(r["task"] for r in group)
    return dict(auc=numerator / denominator if denominator else None, comparable_case_pairs=pairs,
                parent_pairs_within_strata=denominator, covered_cases=covered, covered_parents=len(parents))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source = PARENT / "weights.pt"
    spec = dict(driver=digest(Path(__file__)), weights=digest(source),
                split=digest(BANK / "result.json"), baseline=digest(RANKING / "result.json"),
                design="Paired sensitivity on 1002 previously recorded non-tied native training forks. "
                "The full policy must reproduce its prior greedy direction and reverse/straight logit difference for every fork. "
                "For analysis only, erase explored memory beyond Chebyshev radius 7 or 1 to unknown. Preserve observed A/B "
                "and all position, goal and local features. Seven is the maximum receptive radius of the at-agent feature. "
                "Compute equal-parent ranking of measured beneficial reversals versus harmful ones, including within "
                "family and within family, heading and local exit count. Report which of the two measured actions wins "
                "the argmax and how often the modified inputs instead nominate a third unmeasured action. Fit/held by "
                "the pre-existing preference split. No fitting, rollout, development check or change of deployed inputs.")
    course.register(OUT / "registration.json", spec)
    tasks = {r["task_id"]: r for r in read(FOLDER / "train.json")["native"]}
    cases = read(BANK / "result.json")["cases"]
    prior = {(r["task"], r["step"]): r for group in read(RANKING / "result.json")["cases"].values() for r in group}
    assert len(cases) == len(prior)
    net = Navigator().eval()
    net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["state"])
    from maze.grid import destination
    points = []
    for start in range(0, len(cases), 32):
        encoded, metadata = [], []
        for c in cases[start:start+32]:
            env = course.CourseRide(tasks[c["task"]])
            for char in c["prefix"]:
                assert not env.step(int(char))[1]
            view = env.view()
            straight = MOVES.index(view.last_move)
            reverse = c["best"] if c["kind"] == "reverse" else c["worst"]
            assert view.moved and straight != reverse
            encoded.append(encode(view))
            metadata.append(dict(task=c["task"], step=c["step"], held=c["held"], reverse_wins=c["kind"]=="reverse",
                                 heading=straight, reverse=reverse, family=tasks[c["task"]]["family"],
                                 exits=sum(destination(view.window, (1, 1), m) is not None for m in MOVES)))
        for tag, radius in RADII.items():
            subset = [crop(state, radius) for state in encoded]
            logits = net(*batch(subset, "cpu")) / .25
            for original, masked, z, point in zip(encoded, subset, logits, metadata, strict=True):
                a, b = point["reverse"], point["heading"]
                gap, best = float(z[a]-z[b]), int(z.argmax())
                if tag == "full":
                    old = prior[point["task"], point["step"]]
                    assert best == b and abs(old["gap"]-gap) < 1e-5 and old["reverse_wins"] == point["reverse_wins"]
                point[tag] = dict(gap=gap, chosen=best, erased=int(np.count_nonzero(original[0] != masked[0])))
        points.extend(metadata)
    summaries = {}
    for held in (False, True):
        subset = [r for r in points if r["held"] == held]
        stats = {}
        for tag in RADII:
            rows = [dict(r, gap=r[tag]["gap"]) for r in subset]
            choices = Counter()
            for r in rows:
                a = r[tag]["chosen"]
                kind = "reverse" if a == r["reverse"] else "straight" if a == r["heading"] else "other"
                choices[("beneficial_" if r["reverse_wins"] else "harmful_")+kind] += 1
            change = [abs(r[tag]["gap"] - r["full"]["gap"]) for r in rows]
            stats[tag] = dict(cases=len(rows), parents=len({r["task"] for r in rows}),
                              median_erased=float(np.median([r[tag]["erased"] for r in rows])),
                              median_gap_change=float(np.median(change)), choices=choices,
                              global_auc=area(rows), by_family=matched_auc(rows, ("family",)),
                              same_local=matched_auc(rows, ("family","heading","exits")))
        summaries["held" if held else "fit"] = stats
    course.register(OUT / "result.json", dict(registration=digest(OUT/"registration.json"), scores=summaries, cases=points))
    print("Ranking after hiding distant memory", summaries["held"], flush=True)


if __name__ == "__main__":
    main()
