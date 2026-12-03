"""D01. Privileged dev-only counterfactuals, unavailable to any candidate."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from train import BlindView, Environment, HERE, MOVES, Network, Policy, Status, append, bank, sha
from policy_impl import geometry
import numpy as np
import torch


def episode(case, net, mode):
    family, level = case
    env = Environment(level)
    agent = Policy(net)
    base = agent.encoder.geometry
    goal = level.goal[1] * len(level.grid[0]) + level.goal[0]
    oracle = geometry(level.grid, goal) if mode in ("a","c") else None
    def fields(memory, target):
        partial = base(memory, target)
        if oracle is None:
            result = list(partial)
        else:
            result = list(oracle)
            result[4] = partial[4]
        if mode in ("b","c"):
            result[4] = np.array([0., float(env.refuels>0), float(env.repairs>0)])
        return result
    agent.encoder.geometry = fields
    # Diagnostic evidence may change even if the view is unchanged.
    encoder = agent.encoder._encode
    @lru_cache(maxsize=96)
    def cache(view, refueled, repaired):
        return encoder(view)
    agent.encoder.encode = lambda v:cache(v, bool(env.refuels), bool(env.repairs))
    actions = []
    while env.status is Status.RUNNING:
        action = agent(BlindView.observe(env.view))
        actions.append(str(MOVES.index(action)))
        env.step(action)
    return dict(name=level.title, family=family, status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps, moves="".join(actions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["a","b","c"])
    args = parser.parse_args()
    out = HERE/"runs"/("D01"+args.mode)
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    net = Network()
    weight = HERE/"runs/I02/frozen.pt"
    net.load_state_dict(torch.load(weight, weights_only=True,map_location="cpu"))
    append(out/"meta.jsonl",dict(weights=sha(weight), code=sha(Path(__file__))))
    rows = []
    for case in bank("dev"):
        row = episode(case, net, args.mode)
        append(out/"dev.jsonl",row)
        rows.append(row)
    audit = dict(reasons=dict(Counter(r["status"] for r in rows)),
                 families={f:sum(r["success"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})})
    append(out/"summary.jsonl",audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
