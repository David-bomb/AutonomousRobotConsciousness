"""Подготовить Navigator на полных согласованных успешных поездках политики 39."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from choice39_route_support import OUT as BANK
from early_family39 import LEADER
import elite_budget_checkpoint as trainer
from frontier_data import FOLDER
from leader39_choice_student import ONLINE
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids

OUT = HERE / "route39-training"
ARMS = ("ce-uniform", "ce-close", "gap-uniform", "gap-close")
STEPS = (32, 128, 512, 2048)
MARGIN = .25


def register():
    spec = dict(code=digest(Path(__file__)), source=digest(LEADER/"weights.pt"),
                routes=digest(BANK/"result.json"), trainer=digest(Path(trainer.__file__)),
                transfer=digest(HERE/"own_grpo_transfer.py"), train=digest(FOLDER/"train.json"),
                seed=SEED, arms=ARMS, device="cuda", temperature=.25, lr=.0001,
                prep=STEPS, margin=MARGIN, online=ONLINE[:3], design=(
        "From online39 reuse its 301 free wins and 133 verified one-action rescues with consistent "
        "eight-way public decisions along the entire native route. Exclude all five conflicted paths. "
        "Per update draw eight rescues at the actual changed step, 44 other commands uniformly, "
        "then 44 other commands uniformly or conditional on the old top-two log gap < .25. "
        "All four arms share random quantiles. Compare return-weighted hard cross entropy against "
        "return-weighted squared positive part of (.25 + strongest other logit - target logit) "
        "at temperature .25, alone. Record agreement on all commands of each frozen training route, "
        "separating the correction from earlier/later actions. This diagnostic is not free navigation. "
        "At each cut also measure normal free native40/d32/d16, dev100 and stage100. For each arm "
        "nominate the best by held native40, d32, d16, earlier. Include the overall best by dev, "
        "stage, earlier. Send unique nominees through the same actual online GRPO G4x16 as the "
        "registered direct 39 control, fresh Adam .000025. Repeat the best online arm and control "
        "on seed+1 through the peak budget if it beats both 39 and same-budget direct. Only verified "
        "online dev >=50 stops the program. No altered observations or actions in free evaluations."))
    course.register(OUT/"registration.json", spec)
    return spec


def load():
    report = read(BANK/"result.json")
    assert report["eligible"]
    assert read(BANK/"registration.json")["source"] == digest(LEADER/"weights.pt")
    rows = {k: [] for k in ("packed_grid", "geometry", "local", "action", "reward", "gap")}
    sizes, offsets = [], []
    for tid, info in report["parents"].items():
        if not info["compatible"]:
            continue
        path = BANK/"shards"/(tid+".json")
        receipt = read(path)
        assert digest(path) == report["files"][tid] and digest(path.with_suffix(".npz")) == receipt["sha"]
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as tape:
            ids = tape["state"]
            action = tape["action"]
            assert "".join(map(str, action)) == receipt["commands"]
            assert receipt["reward"] == tape["reward"][0] and receipt["reward"] >= .85
            scores = tape["logp"][ids]
            actual = scores[np.arange(len(ids)), action].copy()
            scores[np.arange(len(ids)), action] = -np.inf
            gap = actual - scores.max(1)
            change = receipt["at"]
            assert np.flatnonzero(gap < 0).tolist() == ([] if change is None else [change])
            for k in ("packed_grid", "geometry", "local"):
                rows[k].append(tape[k][ids])
            rows["action"].append(action)
            rows["reward"].append(np.full(len(ids), receipt["reward"], np.float32))
            rows["gap"].append(gap)
            sizes.append(len(ids))
            offsets.append(-1 if change is None else change)
    data = {k: np.concatenate(v) for k, v in rows.items()}
    data["grids"] = PackedGrids(data.pop("packed_grid"))
    gap = data.pop("gap")
    pools = (np.flatnonzero(gap < 0), np.flatnonzero(gap >= 0),
             np.flatnonzero((gap >= 0) & (gap < MARGIN)))
    starts = np.cumsum([0, *sizes[:-1]])
    changes = np.asarray(offsets)
    assert np.array_equal(pools[0], (starts + changes)[changes >= 0])
    assert len(sizes) == 434 and len(pools[0]) == 133
    return data, pools, (starts, changes)


def draw(rng, pools, close):
    repairs, regular, near = pools
    u = rng.random(96)
    last = near if close else regular
    return np.concatenate([repairs[(u[:8]*len(repairs)).astype(int)],
                           regular[(u[8:52]*len(regular)).astype(int)],
                           last[(u[52:]*len(last)).astype(int)]])


def gap_loss(q, actions, returns):
    logits = q/.25
    target = logits.gather(1, actions[:, None]).squeeze(1)
    others = logits.scatter(1, actions[:, None], -torch.inf)
    violation = F.relu(MARGIN + others.amax(1) - target)
    return (returns * violation.square()).mean()


def check():
    register()
    data, pools, (starts, changes) = load()
    a, b = np.random.default_rng(SEED), np.random.default_rng(SEED)
    for _ in range(500):
        uniform, close = draw(a, pools, False), draw(b, pools, True)
        assert np.array_equal(uniform[:52], close[:52])
        assert np.isin(close[52:], pools[2]).all() and np.isin(close[:8], pools[0]).all()
        assert np.isin(uniform[8:], pools[1]).all()
    q = torch.tensor([[.25, .0, -.5], [.25, .5, -.5], [.25, .225, -.5]], dtype=torch.float64, requires_grad=True)
    act = torch.zeros(3, dtype=torch.long)
    w = torch.tensor([1., .9, .85], dtype=torch.float64)
    loss = gap_loss(q, act, w)
    expected = (.9 * 1.25**2 + .85 * .15**2) / 3
    assert abs(loss.item() - expected) < 1e-12
    assert torch.autograd.gradcheck(gap_loss, (q, act, w))
    loss.backward()
    assert q.grad[0].eq(0).all() and (q.grad[1:, 0] < 0).all() and (q.grad[1:, 1] > 0).all()
    counts = dict(actions=len(data["action"]), routes=len(starts), original=int((changes < 0).sum()),
                  repairs=len(pools[0]), near=len(pools[2]), regular=len(pools[1]))
    course.register(OUT/"check.json", dict(registration=digest(OUT/"registration.json"),
                    counts=counts, matched_draws=500, loss=loss.item(), gradient_check=True))
    print("Route data and loss", counts, flush=True)


@torch.inference_mode()
def agreement(folder, data, routes, device):
    output = folder/"route-agreement.json"
    if output.exists():
        result = read(output)
        assert result["weights"] == digest(folder/"weights.pt") and result["routes"] == digest(BANK/"result.json")
        return result
    net = Navigator().to(device).eval()
    net.load_state_dict(torch.load(folder/"weights.pt", map_location=device, weights_only=True)["state"])
    choices = []
    for i in range(0, len(data["action"]), 64):
        part = slice(i, i+64)
        states = (torch.as_tensor(data[k][part], dtype=dtype, device=device)
                  for k, dtype in (("grids", torch.uint8), ("geometry", torch.long), ("local", torch.float32)))
        choices.append(net(*states).argmax(1).cpu().numpy())
    wrong = np.concatenate(choices) != data["action"]
    starts, changes = routes
    counts = np.add.reduceat(wrong.astype(int), starts)
    rescue = changes >= 0
    repaired = ~wrong[(starts + changes)[rescue]]
    result = dict(weights=digest(folder/"weights.pt"), routes=digest(BANK/"result.json"),
                  original_exact=int((counts[~rescue] == 0).sum()), rescue_exact=int((counts[rescue] == 0).sum()),
                  corrected=int(repaired.sum()), other_misses=int(wrong.sum() - (~repaired).sum()))
    course.register(output, result)
    return result


def main():
    register()
    assert read(OUT/"check.json")["registration"] == digest(OUT/"registration.json")
    assert torch.cuda.is_available()
    data, pools, routes = load()
    held = read(FOLDER/"probe.json")
    points = []
    for step in STEPS:
        for arm in ARMS:
            dest = OUT/arm
            course.register(dest/"registration.json", dict(arm=arm, common=digest(OUT/"registration.json")))
            loss = gap_loss if arm.startswith("gap-") else trainer.objective
            with patch.object(trainer, "OUT", dest), patch.object(trainer, "PARENT", LEADER), \
                 patch.object(trainer, "draw", draw), patch.object(trainer, "objective", loss):
                score = trainer.train("warm", step, data, pools, arm.endswith("-close"), held)
            match = agreement(dest/"models/warm"/str(step), data, routes, "cuda")
            point = dict(arm=arm, step=step, dev=score["dev"], stage=score["stage"], agreement=match,
                         **{k:score["probe"][k]["wins"] for k in ("native", "d32", "d16")})
            points.append(point)
            course.register(dest/("point-"+str(step)+".json"), point)
            print("Route retention", arm, step, point, flush=True)
    nominees = [max((p for p in points if p["arm"] == arm),
                    key=lambda p:(p["native"], p["d32"], p["d16"], -p["step"])) for arm in ARMS]
    nominees.append(max(points, key=lambda p:(p["dev"], p["stage"], -p["step"])))
    course.register(OUT/"nominations.json", dict(points=points, nominees=nominees))
    branches = {"retention39-g1-direct": LEADER}
    for p in nominees:
        name = f"route39-{p['arm']}-{p['step']}"
        branches[name] = OUT/p["arm"]/"models/warm"/str(p["step"])
    results = {name: [] for name in branches}
    for budget in ONLINE[:3]:
        for name, folder in branches.items():
            results[name].extend(transfer(name, folder, [budget]))
            if (HERE/"verified-target.json").exists():
                return
    control = results["retention39-g1-direct"]
    best, index = max(((name, i) for name in list(branches)[1:] for i in range(3)),
                      key=lambda pair: (results[pair[0]][pair[1]]["dev"],
                                        results[pair[0]][pair[1]]["stage"], -pair[1]))
    repeat = {}
    if results[best][index]["dev"] > max(39, control[index]["dev"]):
        for name in (best, "retention39-g1-direct"):
            repeat[name] = transfer(name, branches[name], ONLINE[:index+1], SEED+1)
            if (HERE/"verified-target.json").exists():
                return
    course.register(OUT/"complete.json", dict(registration=digest(OUT/"registration.json"),
                    nominations=digest(OUT/"nominations.json"), results=results, repeat=repeat))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        main()
