"""Fit the move network with route labels, then fit target selection by REINFORCE."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from actor import Actor, Network
from policy import BlindView, MOVES
from maze.environment import Environment, Status
from maze.grid import locations, wave
from maze.levels import Level


SEED = 180742
ROUNDS = 6
TRAIN_PER_FAMILY = 5
WARMUP_PER_FAMILY = 5
DEV_ROUNDS = (2, 4, 6)


def append(path, item):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def levels(path):
    data = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
        data[row["family"]].append(level)
    return data


def teacher_data(train, net, rng, out):
    all_x, all_p, all_y = [], [], []
    for family, members in sorted(train.items()):
        for ix in rng.choice(len(members), WARMUP_PER_FAMILY, replace=False):
            level = members[ix]
            env = Environment(level)
            actor = Actor(net)
            targets = [[level.goal], locations(level.grid, "F"), locations(level.grid, "R")]
            # Only the teacher computes true distances to supply optimum neighbor labels.
            distances = [{p: d for p, d, _ in wave(level.grid, sites)} for sites in targets]
            order = [int(k) for k in rng.permutation([k for k in (1, 2) if targets[k]])] + [0]
            if rng.random() < .25:
                order = [0]
            selected = 0
            start = len(all_x)
            while env.status == Status.RUNNING:
                view = BlindView.observe(env.view)
                pos = actor.prepare(view)
                n = np.asarray(actor.fields.neighbors(view), dtype=int)
                if distances[order[selected]].get(view.position) == 0:
                    selected += 1
                chosen = None
                for k, table in enumerate(distances):
                    if not n.size or not table or not table.get(view.position):
                        continue
                    actions, xx, pp = actor.move_options(view, pos, k, n)
                    true_cost = [table.get((cell % actor.fields.w, cell // actor.fields.w), np.inf)
                                 for cell in n[:, 1]]
                    optimal = np.asarray(true_cost) == min(true_cost)
                    x = np.zeros((8, 9), np.float32)
                    p = np.full(8, -1e5, np.float32)
                    y = np.zeros(8, np.float32)
                    x[actions], p[actions], y[actions] = xx, pp, optimal / optimal.sum()
                    all_x.append(x)
                    all_p.append(p)
                    all_y.append(y)
                    if k == order[selected]:
                        chosen = int(rng.choice(actions[optimal]))
                if chosen is None:
                    raise ValueError(f"No teacher action on {level.title}")
                env.step(MOVES[chosen])
            append(out / "warmup.jsonl", dict(level=level.title, family=family, order=order,
                   rows=len(all_x)-start, steps=env.steps, status=env.status.name,
                   first_row=start))
    tensors = tuple(torch.tensor(np.stack(v)) for v in (all_x, all_p, all_y))
    np.savez_compressed(out / "teacher.npz", features=tensors[0].numpy(),
                        prior=tensors[1].numpy(), labels=tensors[2].numpy())
    return tensors


def episode(level, family, net, rng=None):
    env, actor, decisions = Environment(level), Actor(net), []
    while env.status == Status.RUNNING:
        move = actor.step(BlindView.observe(env.view), sample_rng=rng, decisions=decisions)
        env.step(move)
    row = dict(level=level.title, family=family, steps=env.steps, status=env.status.name,
               refuels=env.refuels, repairs=env.repairs)
    return row, decisions


def evaluate(dev, net, out, tag):
    rows = []
    for family, members in sorted(dev.items()):
        for level in members:
            row, _ = episode(level, family, net)
            append(out / "dev.jsonl", dict(stage=tag, **row))
            rows.append(row)
    success = sum(r["status"] == "SUCCESS" for r in rows)
    steps = sum(r["steps"] for r in rows if r["status"] == "SUCCESS")
    print(tag, success, len(rows), steps, flush=True)
    return dict(success=success, n=len(rows), successful_steps=steps,
                outcomes=dict(Counter(r["status"] for r in rows)))


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if any((out / f).exists() for f in ("dev.jsonl", "rl.jsonl", "warmup.jsonl")):
        raise FileExistsError("Use a fresh output directory for each run")
    begin = time.monotonic()
    train, dev = levels(args.data / "train.jsonl"), levels(args.data / "dev.jsonl")
    net = Network()
    meta = dict(seed=SEED, torch=str(torch.__version__), python=sys.version,
                train_sha256=hashlib.sha256((args.data / "train.jsonl").read_bytes()).hexdigest(),
                dev_sha256=hashlib.sha256((args.data / "dev.jsonl").read_bytes()).hexdigest(),
                rounds=ROUNDS, dev_rounds=DEV_ROUNDS, train_per_family=TRAIN_PER_FAMILY,
                warmup_per_family=WARMUP_PER_FAMILY, dev={})
    meta["dev"]["initial"] = evaluate(dev, net, out, "initial")
    x, p, y = teacher_data(train, net, rng, out)
    optimizer = torch.optim.Adam(net.move.parameters(), lr=.015)
    for epoch in range(12):
        losses = []
        for idx in torch.randperm(len(x)).split(128):
            logits = net.move(x[idx]).squeeze(-1) + p[idx]
            loss = -(logits.log_softmax(dim=1) * y[idx]).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        append(out / "losses.jsonl", dict(stage="move", epoch=epoch, loss=np.mean(losses)))
    torch.save(net.state_dict(), out / "warmup.pt")
    meta["dev"]["pre_rl"] = evaluate(dev, net, out, "pre_rl")
    optimizer = torch.optim.Adam(net.target.parameters(), lr=.035)
    baseline = defaultdict(lambda: .5)
    best = None
    for rd in range(1, ROUNDS + 1):
        losses, returns = [], defaultdict(list)
        for family, members in sorted(train.items()):
            for idx in rng.choice(len(members), TRAIN_PER_FAMILY, replace=False):
                row, decisions = episode(members[idx], family, net, rng)
                reward = float(row["status"] == "SUCCESS")
                returns[family].append(reward)
                append(out / "rl.jsonl", dict(round=rd, reward=reward, **row,
                       decisions=[dict(features=x.tolist(), prior=p.tolist(), choice=c)
                                  for x, p, c in decisions]))
                for x0, p0, choice in decisions:
                    logits = net.target(torch.from_numpy(x0)).squeeze(-1) + torch.from_numpy(p0)
                    logp = logits.log_softmax(dim=0)
                    entropy = -(logp.exp() * logp).sum()
                    losses.append(-(reward - baseline[family]) * logp[choice] - .015 * entropy)
        loss = torch.stack(losses).sum() / (len(returns) * TRAIN_PER_FAMILY)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for family, rr in returns.items():
            baseline[family] = .5 * baseline[family] + .5 * np.mean(rr)
        append(out / "losses.jsonl", dict(stage="reinforce", round=rd, loss=loss.item(),
               terminal_success=sum(sum(r) for r in returns.values())))
        print("RL", rd, sum(sum(r) for r in returns.values()), flush=True)
        if rd in DEV_ROUNDS:
            tag = f"rl{rd}"
            score = evaluate(dev, net, out, tag)
            torch.save(net.state_dict(), out / (tag + ".pt"))
            meta["dev"][tag] = score
            rank = (score["success"], -score["successful_steps"])
            if best is None or rank > best:
                best = rank
                meta["frozen_round"] = rd
                (out / "frozen.pt").write_bytes((out / (tag + ".pt")).read_bytes())
    meta["elapsed_s"] = time.monotonic() - begin
    meta["teacher_rows"] = len(x)
    meta["frozen_sha256"] = hashlib.sha256((out / "frozen.pt").read_bytes()).hexdigest()
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
