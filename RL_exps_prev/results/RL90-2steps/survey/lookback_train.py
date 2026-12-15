"""Paired physical returns when changing an earlier action leading up to an irreversible loss."""
from collections import deque
from hashlib import sha256
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from rescue_train import clone, teacher
from rescue_model import reference, features, Rescue
from policy import ROOT, HERE, MOVES
from search import late_fields
from maze.environment import Environment, Status
from maze.levels import Level


def action(env, pair):
    late = late_fields(env.view)
    return int((reference(env.view, pair)[0] if late is None else late).argmax())


def after(env, pair, first, prefix):
    branch = clone(env)
    actions = bytearray(prefix)
    a = first
    while branch.status is Status.RUNNING:
        view = branch.view
        pair = view.fuel_distance, view.repair_distance
        branch.step(MOVES[a])
        actions.append(a)
        if branch.status is Status.RUNNING:
            a = action(branch, pair)
    return dict(outcome=branch.status.name, steps=branch.steps, actions=actions.hex())


def one(row, folder):
    dst = folder / (row["name"] + ".json")
    arrays = dst.with_suffix(".npz")
    if dst.exists() and arrays.exists():
        return json.loads(dst.read_bytes())["counts"]
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    env = Environment(level, health_period=2)
    oracle = teacher.Teacher(level)
    pair = (None, None)
    prefix = bytearray()
    before = deque(maxlen=8)
    irreversible = None
    tightest = None
    while env.status is Status.RUNNING:
        view = env.view
        late = late_fields(view)
        if late is None:
            q, mask, *_ = reference(view, pair)
            a = int(q.argmax())
            if mask.sum() > 1 and irreversible is None:
                costs = oracle.scores(env)
                feasible = costs < teacher.INF
                if feasible.any():
                    before.append((clone(env), pair, a, q, mask, costs))
                    if not feasible[a]:
                        irreversible = list(before)
                    # For successful reference runs, also challenge the tightest actual fork.
                    slack = min(view.fuel - view.fuel_distance, 2 * view.health - 1 - view.repair_distance)
                    if tightest is None or slack < tightest[0]:
                        tightest = (slack, list(before))
        else:
            a = int(late.argmax())
        pair = view.fuel_distance, view.repair_distance
        env.step(MOVES[a])
        prefix.append(a)
    success = env.status is Status.SUCCESS
    history = irreversible or ((tightest or (None, []))[1])
    candidates = [history[-j] for j in (1, 2, 4, 7) if len(history) >= j]
    if success:
        candidates = candidates[:1]
    labels, masks, xs, trials = [], [], [], []
    for state, prior, actual, base, mask, costs in candidates:
        view = state.view
        alternatives = [int(j) for j in np.flatnonzero(mask) if j != actual]
        alternatives.sort(key=lambda j: (costs[j], -base[j]))
        value = np.full(8, -1., dtype=np.float32)
        value[actual] = float(success)
        for change in alternatives[:2]:
            trial = after(state, prior, change, prefix[:state.steps])
            value[change] = float(trial["outcome"] == "SUCCESS")
            trials.append(dict(at=state.steps, old=actual, new=change, **trial))
        if np.any(value == 1) and np.any(value == 0):
            x, mask = features(view, prior)
            xs.append(x.astype("f2")); masks.append(mask); labels.append(value)
    counts = [1, int(success), len(trials), len(xs), int(not success and len(xs) > 0)]
    np.savez_compressed(arrays, x=xs, m=masks, y=labels)
    dst.write_text(json.dumps(dict(geometry=row["geometry"], id=row["name"], reference=dict(
        outcome=env.status.name, actions=prefix.hex()), counts=counts, alternatives=trials)), encoding="utf8")
    return counts


def collect(start, count):
    assert 11200 <= start and start + count <= 12000 or 10200 <= start and start + count <= 10700
    rows = (ROOT / "results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()[start:start+count]
    folder = HERE / "lookback-data" / f"{start}-{count}"
    folder.mkdir(parents=True, exist_ok=True)
    totals = np.zeros(5, dtype=int)
    for i, line in enumerate(rows, 1):
        totals += one(json.loads(line), folder)
        if i % 25 == 0:
            print(totals.tolist(), flush=True)
    (folder / "summary.json").write_text(json.dumps(dict(zip(
        ["maps", "reference_success", "alternative_episodes", "contrasting_forks", "rescued_maps"],
        totals.tolist())), indent=2), encoding="utf8")


def fit():
    x, m, y = [], [], []
    sources = [*sorted((HERE/"lookback-data").glob("*/summary.json"))]
    for summary in sources:
        for path in sorted(summary.parent.glob("*.npz")):
            with np.load(path) as z:
                if len(z["x"]):
                    x.extend(z["x"]); m.extend(z["m"]); y.extend(z["y"])
    x = torch.from_numpy(np.stack(x)).float(); m = torch.from_numpy(np.stack(m))
    y = torch.from_numpy(np.stack(y))
    actual = x[:,:,0].masked_fill(~m, -1.e6).argmax(1)
    original_lost = torch.where(y.gather(1, actual[:,None]).squeeze(1) == 0)[0]
    torch.manual_seed(53719); torch.set_num_threads(1)
    net = Rescue(x.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=.0004, weight_decay=.012)
    for i in range(650):
        ids = torch.cat([torch.randint(len(x), (48,)), original_lost[torch.randint(len(original_lost), (48,))]])
        valid = y[ids] >= 0
        score = net(x[ids], m[ids]); rewards = y[ids].clamp_min(0)
        utility = (score + x[ids,:,0]).masked_fill(~valid,-1.e6).log_softmax(1)
        loss = F.binary_cross_entropy_with_logits(score[valid], y[ids][valid]) - .6 * (
            (utility * rewards).sum(1)/rewards.sum(1)).mean() + .03 * score[m[ids]].square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    dst = HERE / "lookback.pt"; torch.save(dict(dim=x.shape[-1], state=net.state_dict()), dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(sources=[s.parent.name for s in sources],
        examples=len(x), original_lost=len(original_lost), sha256=sha256(dst.read_bytes()).hexdigest()),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=["collect", "fit"])
    p.add_argument("--start",type=int,default=11200); p.add_argument("--count",type=int,default=400)
    args = p.parse_args()
    if args.action == "collect":
        collect(args.start, args.count)
    else:
        fit()
