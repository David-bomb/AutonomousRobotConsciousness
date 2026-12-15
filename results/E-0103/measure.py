"""Замороженные измерения E-0103 на двух разрешённых банках."""
from datetime import datetime, timezone
from unittest.mock import patch

from protocol import CFG, DEV, DONORS, HERE, SEED, append, course, digest, read, save
from alternatives import PolicyLearner
import torch


def event(folder, label, info):
    row = dict(time=datetime.now(timezone.utc).isoformat(), folder=folder.relative_to(HERE).as_posix(),
               event=label, **info)
    append(HERE / "events.jsonl", row)
    print(row, flush=True)


def initialize(origin, seed):
    learner = PolicyLearner(CFG)
    if origin == "scratch" and seed != SEED:
        torch.manual_seed(seed)
        learner.net = type(learner.net)().cuda()
        learner.optim = torch.optim.Adam(learner.net.parameters(), lr=CFG["lr"])
    if origin != "scratch":
        if origin in DONORS:
            weights = DONORS[origin]
            expected_hash = read(HERE / "registration.json")["donors"][origin]
        else:
            donor = read(HERE/"additional-donors.json")[origin]
            weights = HERE.parent / donor["weights"]
            expected_hash = donor["sha256"]
        assert digest(weights) == expected_hash
        learner.net.load_state_dict(torch.load(weights, weights_only=True, map_location="cuda")["state"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    learner.rng.seed(seed + 1)
    return learner


def measure(net, weights, folder):
    scores = {}
    with patch.object(course, "note", event):
        for label, rows in (("dev", course.assess_rows("dev")), ("stage", course.bank("stage"))):
            target = folder / label
            course.evaluate(net, rows, target, weights)
            rides = read(target / "rides.json")
            assert len(rides) == len(rows) == 100
            assert {r["name"] for r in rides} == {r["name"] for r in rows}
            assert all(bool(r["success"]) == (r["status"] == "SUCCESS") for r in rides)
            assert all(r["steps"] == len(r["commands"]) for r in rides)
            scores[label] = course.summarize(rides)
            if label == "stage":
                scores["skills"] = [sum(r["qualified"] for r in rides if r["stage"] == i) for i in range(1,7)]
    return dict(dev=scores["dev"]["successes"], stage=scores["stage"]["qualified"], skills=scores["skills"],
                bumps=scores["dev"]["bump_rate"], dev_status=scores["dev"]["status"], weights=digest(weights))


def baseline(origin, seed):
    folder = HERE / "baselines" / f"{origin}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    learner = initialize(origin, seed)
    weights = folder / "weights.pt"
    if not weights.exists():
        course.trainer.freeze(learner.net, weights)
    expected = torch.load(weights, weights_only=True, map_location="cuda")["state"]
    assert all(torch.equal(value, expected[key]) for key, value in learner.net.state_dict().items())
    result = measure(learner.net, weights, folder)
    course.register(folder / "summary.json", result)
    print(origin, result, flush=True)
    return result


if __name__ == "__main__":
    for origin in ("scratch", "grpo", "sarsa"):
        baseline(origin, SEED)
