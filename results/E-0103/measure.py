"""Замороженные измерения E-0103 на двух разрешённых банках."""
import journal_io
import json
from unittest.mock import patch

from protocol import CFG, DEV, DONORS, HERE, SEED, course, digest, read, save
from alternatives import PolicyLearner
import torch


def event(folder, label, info):
    journal_io.record(HERE,folder,label,info)


def prepared(folder,cfg,replay,threshold,*,with_weights=True,label=None):
    """Recheck a prepared model, including an interrupted event or leader replay."""
    from night import checked_score
    from frontier import checked_probes
    summary=read(folder/"summary.json")
    expected=json.loads(json.dumps(cfg))
    if label is None:
        label="elite-donor-measured" if cfg["budget"] else "weight-head-measured"
    step_field={"elite-donor-measured":"step","weight-head-measured":"step",
                "return-donor-measured":"adam_updates","conservative-donor-measured":"adam_updates",
                "rollout-donor-measured":None,"weight-merge-measured":None,"weight-turn-measured":None}[label]
    if (not (folder/"config.json").is_file() or read(folder/"config.json")!=expected
            or summary.get("config")!=expected or (step_field and summary.get(step_field)!=cfg["budget"])):
        raise ValueError(f"Wrong prepared model registration: {folder}")
    checked_score(folder,summary)
    scores=checked_probes(folder,folder/"weights.pt")
    if summary.get("probe")!=scores:
        raise ValueError(f"Selection scores differ from the probe tapes: {folder}")
    info=dict(dev=summary["dev"],stage=summary["stage"],held_native=scores["native"]["wins"])
    if label not in ("weight-merge-measured","weight-turn-measured"):
        info["updates"]=cfg["budget"]
    if with_weights:
        info["weights"]=summary["weights"]
    journal_io.record(HERE,folder,label,info,recover=True)
    if threshold is not None and summary["dev"]>=threshold:
        with torch.inference_mode():
            replay(folder)
    return summary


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
