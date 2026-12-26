"""Обучение, отбор на dev и отдельный запуск замороженной политики."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, INITIAL, MOVES, Policy


HERE = Path(__file__).resolve().parent
SEED = 2181202
FINAL_SHA = "76ade35e9e76a6e03f7fc053aa2eb3d037c9a7c4c8d4d95f2eac10b41de36990"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_bank(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = json.loads(line)
        name, family = entry["name"], entry["family"]
        level = Level.parse("\n".join([name, f'{entry["fuel"]} {entry["health"]}', *entry["grid"]]))
        rows.append((name, family, level))
    return rows


def trip(case, weights):
    name, family, level = case
    env = Environment(level)
    agent = Policy(weights)
    moves = []
    while env.status is Status.RUNNING:
        action = agent.choose(BlindView.observe(env.view))
        moves.append(str(MOVES.index(action)))
        env.step(action)
    return dict(name=name, family=family, status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps,
                refuels=env.refuels, repairs=env.repairs, moves="".join(moves))


def batch(task):
    cases, weights = task
    return [trip(case, weights) for case in cases]


def evaluate(pool, cases, weights):
    return [row for part in pool.map(batch, [([c], weights) for c in cases]) for row in part]


def counts(rows):
    families = sorted({row["family"] for row in rows})
    return {"success": sum(row["success"] for row in rows), "n": len(rows),
            "families": {f: sum(r["success"] for r in rows if r["family"] == f) for f in families}}


def train(args, pool):
    trainpath, devpath = (args.data / (key + ".jsonl") for key in ("train", "dev"))
    train_cases, dev = load_bank(trainpath), load_bank(devpath)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Для нового обучения нужен пустой каталог вывода")
    rng = np.random.default_rng(SEED)
    families = sorted({c[1] for c in train_cases})
    if len(families) != 10 or {c[1] for c in dev} != set(families):
        raise ValueError("В train и dev требуются все 10 семейств")
    banks = [[c for c in train_cases if c[1] == fam] for fam in families]
    decks = [[] for _ in banks]

    def stratified_batch():
        cases = []
        for deck, bank in zip(decks, banks):
            if not deck:
                deck.extend(rng.permutation(len(bank)).tolist())
            cases.append(bank[deck.pop()])
        return cases

    weights = INITIAL.copy()
    initial_rows = evaluate(pool, dev, weights)
    save(output / "initial-dev.json", initial_rows)
    print("initial-dev", counts(initial_rows), flush=True)
    history = []
    best = None
    for epoch in range(1, 13):
        noise = rng.normal(size=(6, *weights.shape))
        jobs = []
        for perturb in noise:
            cases = stratified_batch()
            jobs.extend((cases, weights + sign * .45 * perturb) for sign in (1, -1))
        rollouts = list(pool.map(batch, jobs))
        returns = np.array([np.mean([r["success"] for r in rows]) for rows in rollouts]).reshape(-1, 2)
        scale = np.std(returns)
        if scale > 1e-8:
            delta = returns[:, 0] - returns[:, 1]
            weights += .24 * np.mean(delta[:, None, None] * noise, axis=0) / scale
        # Сохраняются обе стороны каждой пары, включая отрицательные исходы.
        save(output / f"train-{epoch:02}.json", rollouts)
        record = dict(epoch=epoch, returns=returns.tolist(), weights=weights.tolist())
        if epoch % 3 == 0:
            dev_rows = evaluate(pool, dev, weights)
            save(output / f"dev-{epoch:02}.json", dev_rows)
            record["dev"] = counts(dev_rows)
            if best is None or record["dev"]["success"] > best["dev"]["success"]:
                best = record.copy()
        history.append(record)
        save(output / "learning.json", history)
        print("epoch", epoch, "train", round(float(returns.mean()), 3), "dev", record.get("dev"), flush=True)
    save(output / "frozen.json", dict(seed=SEED, epoch=best["epoch"], weights=best["weights"],
                                      dev=best["dev"], train_hash=digest(trainpath), dev_hash=digest(devpath),
                                      policy_hash=digest(HERE / "policy.py"), runner_hash=digest(HERE / "run.py")))


def final(args, pool):
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model["policy_hash"] != digest(HERE / "policy.py") or model["runner_hash"] != digest(HERE / "run.py"):
        raise ValueError("Исходники отличаются от замороженной версии")
    if digest(args.test) != FINAL_SHA:
        raise ValueError("Неверная версия финального набора diverse v2")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = evaluate(pool, load_bank(args.test), model["weights"])
    result = dict(model_hash=digest(args.model), test_hash=FINAL_SHA, counts=counts(rows), rows=rows)
    save(args.output, result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("final")
    test.add_argument("--test", type=Path, required=True)
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        (train if args.command == "fit" else final)(args, pool)
