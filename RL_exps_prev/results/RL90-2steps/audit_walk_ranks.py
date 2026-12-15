"""Measure trained F-direction scores over all publicly possible moves on held geometries."""
import json
import sys

import numpy as np

from prepare_wave3 import HERE, SURVEY, digest, encode, put

sys.path.insert(0, str(SURVEY))
from walk_grammar import augmented


def checkpoint(name):
    path = SURVEY / (name + "-rank.npz")
    with np.load(path) as data:
        return tuple(data[key] for key in ("coef", "mean", "scale")), digest(path)


def ranks(features, weights):
    coef, center, scale = weights
    return np.clip((features - center) / scale, -8, 8) @ coef[:-1] + coef[-1]


def evaluate():
    arms = ["fuel-walk", "walk-grammar"]
    frozen = dict(zip(arms, map(checkpoint, arms)))
    groups = {"all": [], "slack_0_or_1": []}
    for index in range(0, 2400, 7):
        name = f"{index:05}.npz"
        with np.load(SURVEY / "fuel-walk-data" / name) as base, np.load(SURVEY / "walk-grammar-data" / name) as grammar:
            assert str(base["geometry"]) == str(grammar["geometry"])
            truth = base["down"]
            assert np.array_equal(truth, grammar["down"])
            if not len(truth):
                continue
            original = base["features"]
            possible = original[:, :, 0] > 0
            assert possible.any(axis=1).all() and not (truth & ~possible).any()
            expanded = np.stack([augmented(g, x) for g, x in zip(grammar["stats"], original)])
            chosen = [base["own"]]
            for arm, features in zip(arms, (original, expanded)):
                q = ranks(features, frozen[arm][0])
                chosen.append(np.where(possible, q, -np.inf).argmax(axis=1))
            rows = np.arange(len(truth))[:, None]
            observations = truth[rows, np.column_stack(chosen)]
            groups["all"].append(observations)
            groups["slack_0_or_1"].append(observations[base["slack"] <= 1])
    result = {}
    for cohort, pieces in groups.items():
        hits = np.concatenate(pieces)
        base = hits[:, 0]
        result[cohort] = {"states": len(base), "wave9": int(base.sum())}
        for col, arm in enumerate(arms, 1):
            other = hits[:, col]
            result[cohort][arm] = dict(correct=int(other.sum()), gained=int((other & ~base).sum()),
                                       lost=int((base & ~other).sum()))
    result["weights"] = {arm: frozen[arm][1] for arm in arms}
    result["held_geometries"] = len(range(0, 2400, 7))
    result["metric"] = "First move decreases the real F reading. Candidate moves come only from the partial-board unrestricted walk support. This is a per-state diagnostic of raw ranks before deployment gates."
    put(SURVEY / "walk-rank-audit.json", encode(result))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    evaluate()
