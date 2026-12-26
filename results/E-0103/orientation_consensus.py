"""Учебный контроль согласованности оценок команд при восьми ориентациях одной карты."""
from collections import Counter
from pathlib import Path

import torch

from frontier_data import FOLDER
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed
from teacher_fork_probe import ACTOR, OUT as BASE

OUT = HERE / "orientation-consensus"
MODES = ("logits", "probabilities")
MAPS = [action_map(turns, bool(mirror)) for mirror in (0, 1) for turns in range(4)]


@torch.inference_mode()
def drive(row, net, mode):
    envs = [course.CourseRide(transformed(row, turns, bool(mirror)))
            for mirror in (0, 1) for turns in range(4)]
    reference = course.CourseRide(row)
    cache = {}
    permutations = torch.tensor(MAPS)
    agreement = Counter()
    while True:
        view = reference.view()
        assert view == envs[0].view()
        if view not in cache:
            images = [encode(env.view()) for env in envs]
            logits = net(*batch(images, "cpu")).gather(1, permutations)
            scores = (logits / .25).softmax(1) if mode == "probabilities" else logits
            action = int(scores.mean(0).argmax())
            cache[view] = (action, int((logits.argmax(1) == action).sum()))
        action, votes = cache[view]
        agreement[votes] += 1
        _, done = reference.step(action)
        for mapping, env in zip(MAPS, envs, strict=True):
            assert env.step(mapping[action])[1] == done
        if done:
            break
    result = reference.record()
    for mapping, env in zip(MAPS, envs, strict=True):
        alt = env.record()
        assert all(result[k] == alt[k] for k in ("status", "success", "steps", "bumps", "actual_return", "repairs", "refuels"))
        assert alt["commands"] == "".join(str(mapping[int(a)]) for a in result["commands"])
    return dict(ride=result, agreement=agreement)


def main():
    torch.set_num_threads(1)
    bank = {r["task_id"]:r for r in read(FOLDER / "train.json")["native"]}
    split = read(BASE / "registration.json")["split"]
    assert len(set(split["fit"] + split["selection"])) == 240
    weights = ACTOR / "weights.pt"
    proof = read(ACTOR / "dev-native-cpu-replay.json")
    assert proof["dev"] == 28 and proof["weights"] == digest(weights)
    course.register(OUT / "registration.json", dict(driver=digest(Path(__file__)), donor=digest(weights),
        train=digest(FOLDER / "train.json"), split=split, modes=MODES, temperature=.25,
        design="Train-only diagnostic. Score eight physically rotated/reflected versions of the same public observation with one frozen GRPO. Convert each score vector into native action order. Compare averaging logits versus policies at T=.25; one greedy action advances all orientations. Original greedy native control previously recorded on each of the same maps.",
        rule="Select on 120 train maps by net new wins, then rescues, then fewer commands. Confirm the selected rule on 120 different train maps. If it gains at least three net wins and at least five rescues there, compare teaching a single unmodified student this symmetry on training states vs the original donor labels. No multi-view candidate on dev."))
    net = Navigator().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state"])
    modes = MODES
    for label in ("fit", "selection"):
        counts = {mode:Counter() for mode in modes}
        for tid in split[label]:
            if (HERE / "verified-target.json").exists():
                return
            row = bank[tid]
            baseline = read(BASE / label / (tid + ".json"))["base"]
            assert row["name"] == baseline["name"] and "train" in row["name"]
            path = OUT / label / (tid + ".json")
            if not path.exists():
                course.register(path, {mode:drive(row, net, mode) for mode in modes})
            rides = read(path)
            assert set(rides) == set(modes)
            for mode, entry in rides.items():
                r = entry["ride"]
                a, b = bool(baseline["success"]), bool(r["success"])
                counts[mode].update(maps=1, base=int(a), wins=int(b), net=int(b)-int(a),
                                    rescued=int(b and not a), lost=int(a and not b), commands=r["steps"],
                                    unanimous=entry["agreement"].get("8", 0), bumps=r["bumps"])
        winner = min(modes, key=lambda mode:(-counts[mode]["net"], -counts[mode]["rescued"], counts[mode]["commands"], mode))
        c = counts[winner]
        course.register(OUT / (label + ".json"), dict(counts=counts, selected=winner,
                        eligible=(c["net"] >= 3 and c["rescued"] >= 5) if label=="selection" else None))
        print(label, winner, counts, flush=True)
        modes = (winner,)


if __name__ == "__main__":
    main()
