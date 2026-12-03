"""Verify the frozen development scores and target reselection on a controlled fixture."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from actor import Actor, Network
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView
from train import levels


def architectural_checks():
    # A hand-set policy supplies a witness of reachability independently of learning.
    level = Level.parse("fixture\n100 100\nA.F" + "." * 24 + "R..F..B")
    env = Environment(level)
    net = Network()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.target[0].weight[0, 1] = 1.
        net.target[2].weight[0, 0] = 16.
        net.target[0].weight[1, 0] = 1.
        net.target[2].weight[0, 1] = 4.
    actor = Actor(net)
    entries, transitions = [], []
    while env.steps < 35 and env.status is Status.RUNNING:
        raw = env.view
        view = BlindView.observe(raw)
        assert view == BlindView.observe(replace(raw, fuel=1, health=2))
        prev_mode = actor.mode
        action = actor.choose(view)
        if prev_mode != actor.mode:
            transitions.append([env.steps, prev_mode, int(actor.mode)])
        env.step(action)
        if env.view.window[1][1] == "F" and actor.mode == 1:
            entries.append(env.steps)
    assert len(entries) >= 2
    assert any(prev == 0 and k == 1 for _, prev, k in transitions)
    long_level = Level.parse("long\n100 100\nAF" + "." * 300 + "B")
    env = Environment(long_level)
    view = BlindView.observe(env.view)
    actor = Actor(net)
    pos = actor.prepare(view)
    choices, _, prior = actor.target_options(view, pos)
    g = actor.fields.estimate[0][pos]
    assert g > 256
    assert np.isclose(prior[choices == 1], np.log2((g + 1) / 2) - .15)
    return dict(controlled_targeted_F_arrivals=entries,
                mode_transitions=[[t, None if a is None else int(a), b] for t, a, b in transitions],
                uncapped_goal_estimate=g, changed_gauge_projection_equal=True)


def main(args):
    base = args.release
    meta = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    frozen = base / "frozen.pt"
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == meta["frozen_sha256"]
    stage = "rl" + str(meta["frozen_round"])
    expected = {}
    for line in (base / "dev.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["stage"] == stage:
            expected[row["level"]] = row
    totals, families = Counter(), Counter()
    for family, members in sorted(levels(args.dev).items()):
        for level in members:
            env, actor = Environment(level), Actor.load(frozen)
            arrivals = Counter()
            switched = False
            while env.status is Status.RUNNING:
                previous = actor.mode
                move = actor.choose(BlindView.observe(env.view))
                if previous == 0 and actor.mode in (1, 2):
                    switched = True
                env.step(move)
                tile = env.view.window[1][1]
                if (actor.mode, tile) in ((1, "F"), (2, "R")):
                    arrivals[tile] += 1
            out = expected.pop(level.title)
            assert (out["steps"], out["status"], out["refuels"], out["repairs"]) == (
                    env.steps, env.status.name, env.refuels, env.repairs)
            totals["matched"] += 1
            totals["switched_from_goal"] += int(switched)
            totals["repeated_targeted_service"] += int(any(n > 1 for n in arrivals.values()))
            families[family] += int(env.status == Status.SUCCESS)
    assert not expected
    before = torch.load(base / "warmup.pt", weights_only=True, map_location="cpu")
    after = torch.load(frozen, weights_only=True, map_location="cpu")
    deltas = {key: float(torch.linalg.vector_norm(after[key] - before[key])) for key in before}
    assert any(value > 0 for key, value in deltas.items() if key.startswith("target."))
    assert all(value == 0 for key, value in deltas.items() if key.startswith("move."))
    result = dict(architecture=architectural_checks(), dev=dict(totals),
                  family_success=dict(families), warmup_to_frozen_l2=deltas)
    print(json.dumps(result, indent=2))
    (base / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    main(parser.parse_args())
