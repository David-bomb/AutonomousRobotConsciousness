"""V72-AUDIT-1. Independent T01 replay and recount of the authors' branch logs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = HERE.parent / "runs"
sys.path[:0] = [str(HERE.parent), str(ROOT / "results/E-0018"), str(ROOT)]
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level

BANK = ROOT / "results/E-0020/train-t01/train.jsonl"
BANK_HASH = "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
MOVES = tuple(Move)


def load(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines()]


def independent_env(row):
    return Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))


def snap(env):
    return (env.position, env.steps, env.fuel, env.health, env.refuels, env.repairs, env.view,
            env._memory.grid, env.status, env.last_move, env.moved, env.limit, env.health_period)


def replay(row, rec, length=None):
    e = independent_env(row)
    root = None
    for i, c in enumerate(rec["moves"]):
        assert e.status == Status.RUNNING
        if i == length:
            root = snap(e)
        e.step(MOVES[int(c)])
    assert e.status != Status.RUNNING
    assert (e.steps, e.status.name, e.refuels, e.repairs) == tuple(rec[k] for k in ("steps", "status", "refuels", "repairs"))
    assert rec["success"] == int(e.status is Status.SUCCESS)
    assert rec["reward"] == rec["success"] - .0005 * min(e.steps, 200)
    return root


def quantile(ids, probs, value):
    cdf = 0.
    for j, p in zip(ids, probs):
        cdf += p
        if value < cdf:
            return int(j)
    return int(ids[-1])


def stream(index, k):
    return np.random.default_rng(np.random.SeedSequence([72003, index, k]))


def independent_actions(row, rec):
    from common import initial
    from policy_impl import Policy, BlindView
    import torch
    torch.set_num_threads(1)
    model = initial()
    actor = Policy(model)
    e = independent_env(row)
    movement, reservoir = stream(rec["i"], 0), stream(rec["i"], 1)
    n = 0
    root_at = None
    root_probs = None
    for i, c in enumerate(rec["episode"]["moves"]):
        _, ids, probs = actor.distribution(BlindView.observe(e.view))
        if len(ids) > 1:
            n += 1
            if reservoir.integers(n) == 0:
                root_at = i
                root_probs = probs
        predicted = quantile(ids, probs, movement.random())
        assert predicted == int(c)
        e.step(MOVES[predicted])
    assert (root_at, n) == (rec["root"], rec["choices"])
    assert np.allclose(root_probs, rec["probabilities"], atol=1e-6, rtol=0)
    checked = 0
    # Reverse branch visitation order; start a fresh actor and simulator for each.
    for branch in reversed(rec["branches"]):
        actor = Policy(model)
        e = independent_env(row)
        rng = np.random.default_rng(rec["suffix_seed"])
        for i, c in enumerate(branch["moves"]):
            if i > root_at:
                _, ids, probs = actor.distribution(BlindView.observe(e.view))
                assert quantile(ids, probs, rng.random()) == int(c)
                checked += 1
            e.step(MOVES[int(c)])
        assert e.status.name == branch["status"]
    return dict(name=row["name"], origin=e.level.start, original_commands=rec["episode"]["steps"],
                suffix_choices_checked=checked, root_at=root_at, branches=len(rec["branches"]))


def pilot(bank, order):
    source = {}
    arms = {}
    for arm in "AS":
        rows = [r for r in load(RUN / ("A01p-" + arm) / "episodes.jsonl") if r["update"] == 1]
        assert [r["i"] for r in rows] == order[:8]
        source[arm] = rows
        output = []
        for r in rows:
            entry = bank[r["i"]]
            assert (entry["name"], entry["family"]) == (r["name"], r["family"])
            root = replay(entry, r["episode"], r.get("root"))
            assert r["suffix_seed"] == int(stream(r["i"], 2).integers(0, 2**62))
            for b in r.get("branches", []):
                assert b["moves"][:r["root"]] == r["episode"]["moves"][:r["root"]]
                assert int(b["moves"][r["root"]]) == b["first"]
                assert root == replay(entry, b, r["root"])
            if r["choices"]:
                ids = [b["first"] for b in r["branches"]]
                assert ids == sorted(set(ids)) and len(ids) >= 2
                assert quantile(ids, r["probabilities"], stream(r["i"], 3).random()) == r["sampled_action"]
            output.append(dict(name=r["name"], root=r.get("root"), ends=[b["status"] for b in r.get("branches", [])],
                               commands=r["episode"]["steps"] + sum(b["steps"] for b in r.get("branches", []))))
        arms[arm] = output
    assert source["A"] == source["S"]
    selected = next((r for r in source["A"] if r["choices"]), None)
    policy_check = independent_actions(bank[selected["i"]], selected) if selected else None
    return dict(equivalent_before_update=True, physical_replays=arms, initial_policy=policy_check)


def complete(bank, order):
    target = json.loads((RUN / "A01-budget/result.json").read_bytes())["updates"]
    report = {}
    for arm in "AS":
        stages = [RUN / f"A01{suffix}-{arm}" for suffix in ("p", "t")]
        episodes = sum((load(s / "episodes.jsonl") for s in stages), [])
        updates = sum((load(s / "updates.jsonl") for s in stages), [])
        assert [r["i"] for r in episodes] == order[:8*target] and len(episodes) == 8*target
        assert [r["update"] for r in updates] == list(range(1, target+1))
        bins = []
        for j, u in enumerate(updates):
            var = 0.
            forks = commands = verified_steps = changed_reward = changed_success = 0
            for r in episodes[8*j:8*(j+1)]:
                assert (r["update"], r["name"]) == (u["update"], bank[r["i"]]["name"])
                commands += r["episode"]["steps"]
                if not r["choices"]:
                    continue
                forks += 1
                q = np.array([b["reward"] for b in r["branches"]])
                p = np.array(r["probabilities"])
                assert len(set(b["first"] for b in r["branches"])) == len(p)
                for b in r["branches"]:
                    assert b["reward"] == b["success"] - .0005 * min(200, b["steps"])
                    commands += b["steps"] - r["root"]
                    if r["verified"]:
                        verified_steps += b["steps"]
                changed_reward += len(set(q)) > 1
                changed_success += len({b["success"] for b in r["branches"]}) > 1
                # trace Cov = E||G||² - ||E G||², in softmax-input coordinates
                dev = q - p @ q
                norm2 = 1 - 2*p + p@p
                var += r["choices"]**2 * (p @ (dev**2 * norm2) - (p*dev) @ (p*dev))
            assert (u["roots"], u["informative"]) == (forks, changed_reward)
            assert np.isclose(var, u["covariance_trace_sum"], atol=1e-4, rtol=2e-5), (j, var, u)
            assert u["device"] == "cuda" and u["peak"] <= .45 * 1024**3
            bins.append(dict(update=u["update"], native_commands=commands, verifier_commands=verified_steps,
                             total_physical_calls=commands+verified_steps, forks=forks,
                             differing_returns=changed_reward, differing_finishes=changed_success,
                             covariance_trace=var, gpu=u["gpu"], weight_shift=u["weights"],
                             probability_shift=u["physical_probability"], grad=u["gradient"]))
        report[arm] = bins
    return dict(target=target, batches=report)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "complete"))
    stage = parser.parse_args().stage
    if sha256(BANK.read_bytes()).hexdigest() != BANK_HASH:
        raise ValueError("Unexpected T01")
    bank = load(BANK)
    order = json.loads((RUN / "A-LOCK/order.json").read_bytes())
    report = (pilot if stage == "pilot" else complete)(bank, order)
    with (HERE / f"V72-AUDIT-1-{stage}.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("physical_replays", "batches")}))
