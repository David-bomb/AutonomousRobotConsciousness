"""Проверка обновлений весов и воспроизведение поездок первой серии по логу."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from maze.environment import Environment, Status
from maze.interface import Move
from policy import INITIAL
from run import digest, load_bank, save


def verify(data, fit):
    history = json.loads((fit / "learning.json").read_bytes())
    frozen = json.loads((fit / "frozen.json").read_bytes())
    bank = load_bank(data / "train.jsonl")
    dev = load_bank(data / "dev.jsonl")
    cases = {c[0]: c for c in bank + dev}
    for split in ("train", "dev"):
        assert frozen[f"{split}_hash"] == digest(data / f"{split}.jsonl")
    assert len(history) == 12 and len(cases) == len(bank) + len(dev)
    state = np.random.default_rng(frozen["seed"])
    groups = [[c[0] for c in bank if c[1] == f] for f in sorted({c[1] for c in bank})]
    decks = [[] for _ in groups]
    weights = INITIAL.copy()
    used = Counter()
    stats = Counter()

    def replay(row):
        _, family, level = cases[row["name"]]
        assert row["family"] == family
        env = Environment(level)
        for token in row["moves"]:
            env.step(tuple(Move)[int(token)])
        assert env.status is not Status.RUNNING and env.status.name == row["status"]
        assert int(env.status is Status.SUCCESS) == row["success"]
        assert (env.steps, env.refuels, env.repairs) == (row["steps"], row["refuels"], row["repairs"])
        stats.update(episodes=1, actions=env.steps)
        return int(env.status is Status.SUCCESS)

    chosen = None
    for step, rec in enumerate(history, start=1):
        pairs = json.loads((fit / f"train-{step:02}.json").read_bytes())
        perturbations = state.normal(size=(6, *weights.shape))
        returns = np.zeros((6, 2))
        for pair in range(6):
            names = []
            for deck, pool in zip(decks, groups):
                if not deck:
                    deck.extend(state.permutation(len(pool)))
                names.append(pool[deck.pop()])
            for side in range(2):
                rows = pairs[2*pair + side]
                assert [r["name"] for r in rows] == names
                returns[pair, side] = sum(replay(r) for r in rows) / len(names)
                used.update(names)
        np.testing.assert_array_equal(returns, rec["returns"])
        dispersion = returns.std()
        if dispersion > 1e-8:
            change = np.sum(perturbations * (returns[:, 0]-returns[:, 1])[:, None, None], axis=0)
            weights += .24 * change / (len(perturbations) * dispersion)
        np.testing.assert_allclose(weights, rec["weights"], atol=1e-12, rtol=0)
        if "dev" in rec:
            devrows = json.loads((fit / f"dev-{step:02}.json").read_bytes())
            assert [r["name"] for r in devrows] == [c[0] for c in dev]
            wins = sum(replay(row) for row in devrows)
            assert wins == rec["dev"]["success"]
            if chosen is None or wins > chosen[1]:
                chosen = (step, wins)
    assert chosen == (frozen["epoch"], frozen["dev"]["success"])
    np.testing.assert_array_equal(history[chosen[0]-1]["weights"], frozen["weights"])
    return dict(train_unique=len(used), train_episodes=used.total(), updates=len(history),
                replayed=dict(stats), selected_epoch=chosen[0], selected_dev=chosen[1],
                different_weights=int(np.count_nonzero(INITIAL != np.asarray(frozen["weights"]))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.data, args.fit)
    save(args.out, result)
    print(result)
