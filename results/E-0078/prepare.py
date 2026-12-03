import argparse
from collections import Counter

from common import (BANK, LABELS, RUN, BlindView, Encoder, MOVES, Status, admitted, append, env, initial,
                    json, lock, np, output, read, split, torch, write)
from mass_policy import action_mass
from maze.grid import destination, wave


def math_check(out):
    examples = (([.4, .26, .24, .10], [0, 1, 1, 2]), ([.5, .5], [2, 1]), ([.3, .7], [5, 5]))
    results = []
    for probabilities, commands in examples:
        cmd = torch.tensor(commands)
        p = torch.tensor(probabilities, dtype=torch.float64)
        for mode in ("SUM", "MAX"):
            result = action_mass(p.log(), cmd, mode)
            expected = np.array([(sum if mode == "SUM" else lambda x: max(x, default=0))(
                [v for v, c in zip(probabilities, commands) if c == i]) for i in range(8)])
            expected /= expected.sum()
            np.testing.assert_allclose(result.numpy(), expected, atol=1e-12)
            results.append(dict(mode=mode, commands=commands, actual=result.tolist(), choice=int(result.argmax())))
    assert results[0]["choice"] == 1 and results[1]["choice"] == 0
    for mode in ("SUM", "MAX"):
        x = torch.tensor([.1, -.4, .9, .3], dtype=torch.float64, requires_grad=True)
        cmd = torch.tensor([0, 1, 1, 2])
        assert torch.autograd.gradcheck(lambda z: action_mass(z, cmd, mode), (x,))
    write(out / "result.json", dict(examples=results, gradient_checks=2))


def observe(row, label, model, out, group):
    scene = env(row)
    encoder = Encoder(model.source)
    width = len(scene.level.grid[0])
    services = list(zip(label["kinds"], map(tuple, label["sites"])))
    visited, lengths = set(), {}
    path = list(map(tuple, label["path"]))
    steps = len(path) - 1
    samples = {k * steps // 4 for k in range(4)}
    moves = []
    for i, nxt in enumerate(path[1:]):
        assert scene.status is Status.RUNNING and scene.position == path[i]
        if i in samples:
            target = next((p for kind, p in services if kind not in visited), scene.level.goal)
            if target not in lengths:
                lengths[target] = {point: d for point, d, _ in wave(scene.level.grid, [target])}
            d = lengths[target]
            true_moves = [a for a, move in enumerate(MOVES)
                          if d.get(destination(scene.level.grid, scene.position, move)) == d[scene.position] - 1]
            x, rank, commands, base, sites = encoder.encode(BlindView.observe(scene.view))
            slot = int(np.flatnonzero(sites == target[1] * width + target[0])[0])
            assert true_moves
            append(out / "snapshots.jsonl", dict(name=row["name"], family=row["family"], group=group, step=i,
                   scores=rank.tolist(), commands=commands.tolist(), base=base, label=slot, true_moves=true_moves))
        dx, dy = nxt[0] - scene.position[0], nxt[1] - scene.position[1]
        a = next(j for j, move in enumerate(MOVES) if move.value == (dx, dy))
        scene.step(MOVES[a])
        if scene.position != nxt or scene.moved is not True:
            raise ValueError("witness did not execute")
        symbol = scene.level.grid[nxt[1]][nxt[0]]
        if symbol in "FR":
            visited.add(symbol)
        moves.append(str(a))
    assert scene.status is Status.SUCCESS and scene.steps == steps
    append(out / "episodes.jsonl", dict(name=row["name"], steps=steps, moves="".join(moves),
           status=scene.status.name, refuels=scene.refuels, repairs=scene.repairs, group=group))


def summarize(out):
    data = read(RUN / "AM01p/snapshots.jsonl") + read(out / "snapshots.jsonl")
    assert len({r["name"] for r in data if r["group"] == "tune"}) == 100
    assert len({r["name"] for r in data if r["group"] == "held"}) == 200
    temperatures = (.7, 1., 1.5, 2.)
    def distribution(r, temp):
        scores = np.asarray(r["scores"], dtype=float) / temp
        p = np.exp(scores - scores.max())
        return p / p.sum()
    losses = {t: float(np.mean([-np.log(distribution(r, t)[r["label"]]) for r in data if r["group"] == "tune"]))
              for t in temperatures}
    chosen = min(losses, key=lambda t: (losses[t], abs(t-1), t))
    counts = Counter()
    for r in data:
        if r["group"] != "held":
            continue
        probs = distribution(r, chosen)
        commands, label, truth = r["commands"], r["label"], r["true_moves"]
        counts["held"] += 1
        counts["shared"] += int(len(set(commands)) < len(commands))
        counts["address_correct"] += int(probs.argmax() == label)
        counts["command_of_true_address_correct"] += int(commands[label] in truth)
        votes = {}
        for mode in ("SUM", "MAX"):
            p = action_mass(torch.tensor(probs).log(), torch.tensor(commands), mode).numpy()
            votes[mode] = int(p.argmax())
            good = votes[mode] in truth
            counts[mode + "_correct"] += int(good)
            counts[mode + "_proxy_correct"] += int(votes[mode] == commands[label])
            counts[mode + "_optimal_mass"] += float(p[truth].sum())
        counts["different"] += int(votes["SUM"] != votes["MAX"])
        append(out / "held.jsonl", dict(name=r["name"], step=r["step"], target_command=commands[label],
               true_moves=truth, votes=votes, temperature=chosen))
    write(out / "result.json", dict(temperature=chosen, tune_nll=losses, counts=counts))


def collect(out, pilot):
    roles = split()
    bank = read(admitted(BANK))
    labels = {row["name"]: row for row in read(admitted(LABELS))}
    model = initial()
    for group in ("tune", "held"):
        for block in roles[group]:
            selected = block[:1] if pilot else block[1:]
            if group == "held":
                selected = [] if pilot else block
            for idx in selected:
                row = bank[idx]
                observe(row, labels[row["name"]], model, out, group)
    if not pilot:
        summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=("AM-LOCK", "AM-MATH", "AM01p", "AM01t"))
    tag = parser.parse_args().tag
    torch.set_num_threads(1)
    out = output(tag)
    if tag == "AM-LOCK":
        lock(out)
    elif tag == "AM-MATH":
        math_check(out)
    else:
        collect(out, tag == "AM01p")
