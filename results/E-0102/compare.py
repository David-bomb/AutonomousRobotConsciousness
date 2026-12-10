"""Парное обучение GRPO по сохранённым учебным картам победителя E-0101."""
import json
from datetime import datetime, timezone
from unittest.mock import patch

from paired_curriculum import HERE, CFG, course, curriculum, expected_registration, source_hashes
from alternatives import PolicyLearner, GROUP, TEMPERATURE
from common import SEED, VALID_HASH, append, digest, read, save

ARMS = ("scratch", "sarsa")


def event(folder, label, info):
    row = dict(time=datetime.now(timezone.utc).isoformat(), folder=folder.relative_to(HERE).as_posix(),
               event=label, **info)
    append(HERE / "events.jsonl", row)
    print(json.dumps(row), flush=True)


def train_arm(arm, blocks, stage):
    root = HERE / arm
    root.mkdir(exist_ok=True)
    learner = PolicyLearner(CFG)
    if arm == "sarsa":
        state = course.torch.load(course.START / "weights.pt", map_location="cuda", weights_only=True)["state"]
        learner.net.load_state_dict(state)
    assert learner.commands == learner.updates == 0 and not learner.optim.state
    assert next(learner.net.parameters()).is_cuda
    weights = root / "initial.pt"
    if weights.exists():
        state = course.torch.load(weights, map_location="cuda", weights_only=True)["state"]
        assert all(course.torch.equal(v, state[k]) for k, v in learner.net.state_dict().items())
    else:
        course.trainer.freeze(learner.net, weights)
    course.evaluate(learner.net, stage, root / "before", weights)
    weak = {}
    for i, (phase, seed, pools) in enumerate(blocks, 1):
        if i == 6:
            weak = {}  # новая очередь при переходе от mixed к adaptive, как в E-0101
        folder = root / f"b{i:02}"
        weak = course.train(learner, *pools, weak, folder, seed, "grpo")
        weights = folder / "weights.pt"
        targets = stage if i <= 5 else [r for r in stage if r["stage"] == 6]
        course.evaluate(learner.net, targets, folder / "stage", weights)
    course.evaluate(learner.net, course.assess_rows("dev"), root / "dev", weights)
    return weights


def main():
    blocks, sources = curriculum()
    stage = course.bank("stage")
    registration = dict(arms=list(ARMS), cfg=CFG, seed=SEED, group=GROUP,
        temperature=TEMPERATURE, epochs=2, clip=[.8, 1.2], reward=course.previous.NAME,
        reference="shortest physically feasible route", budget_per_block=course.BUDGET,
        stop="12 blocks per arm; full current pool coverage; no selection by validation",
        selection="last checkpoint of both arms; freeze both before opening E-0020",
        primary="paired difference in greedy E-0020 finishes on the same 100 maps", official=VALID_HASH,
        data="same archived training pools and starts; independent on-policy rollouts and priority retries",
        torch=course.torch.__version__, gpu=course.torch.cuda.get_device_name(), cuda=course.torch.version.cuda,
        sources=source_hashes(), archived_blocks=sources)
    original = HERE / "registration.json"
    if original.exists() or (HERE/"source-revision.json").exists():
        if registration != expected_registration():
            raise ValueError("Paired run differs from its registration")
    else:
        course.register(original, registration)
    with patch.object(course, "note", event):
        weights = {arm:train_arm(arm, blocks, stage) for arm in ARMS}
        assert digest(HERE / "scratch/initial.pt") != digest(HERE / "sarsa/initial.pt")
        course.register(HERE / "nomination.json", {arm:dict(path=p.relative_to(HERE).as_posix(), sha256=digest(p))
                                                   for arm, p in weights.items()})
        validation = course.assess_rows("official")
        assert len(validation) == len({r["name"] for r in validation}) == 100
        outcomes = {}
        for arm, p in weights.items():
            net = PolicyLearner(CFG).net
            net.load_state_dict(course.torch.load(p, map_location="cuda", weights_only=True)["state"])
            folder = HERE / arm / "validation"
            course.evaluate(net, validation, folder, p)
            outcomes[arm] = {r["name"]:r["success"] for r in read(folder / "rides.json")}
        a, b = (outcomes[arm] for arm in ARMS)
        assert a.keys() == b.keys()
        save(HERE / "result.json", dict(finishes={arm:sum(v.values()) for arm,v in outcomes.items()},
             both=sum(a[n] and b[n] for n in a), scratch_only=sum(a[n] and not b[n] for n in a),
             sarsa_only=sum(b[n] and not a[n] for n in a), neither=sum(not a[n] and not b[n] for n in a)))


if __name__ == "__main__":
    main()
