"""Выбрать единственный контроллер по dev до доступа к итоговому банку."""
import argparse
import hashlib
import json
from pathlib import Path

from maze.environment import Environment, Status
from policy import BlindView, MOVES, Policy
from run import FINAL_SHA, HERE, counts, digest, load_bank, save


def file_hash(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def seal(output):
    base = json.loads((HERE / "fit/frozen.json").read_bytes())
    actor = json.loads((HERE / "actor/summary.json").read_bytes())
    chosen_round = actor["frozen_round"]
    actor_score = actor["dev"][f"rl{chosen_round}"]["success"]
    scores = {"linear": base["dev"]["success"], "neural": actor_score}
    for split in ("train", "dev"):
        data = HERE / "data" / (split + ".jsonl")
        if (base[f"{split}_hash"] != digest(data) or
                actor[f"{split}_sha256"] != file_hash(f"data/{split}.jsonl")):
            raise ValueError(f"Разные выборки: {split}")
    if actor["frozen_sha256"] != file_hash("actor/frozen.pt"):
        raise ValueError("Вес нейронной политики изменился")
    if base["policy_hash"] != digest(HERE / "policy.py") or base["runner_hash"] != digest(HERE / "run.py"):
        raise ValueError("Код первой политики изменился после обучения")
    selected = "neural" if scores["neural"] > scores["linear"] else "linear"
    files = ("fit/frozen.json", "actor/frozen.pt", "actor/actor.py", "actor/train.py", "actor/summary.json",
             "policy.py", "run.py", "release.py", "selection.md")
    save(output, dict(selected=selected, dev=scores, epoch=base["epoch"], neural_round=chosen_round,
                      sha256={s: file_hash(s) for s in files}))


def final(sealed, bank, output):
    manifest = json.loads(sealed.read_bytes())
    if not all(file_hash(k) == v for k, v in manifest["sha256"].items()):
        raise ValueError("Состав замороженного решения изменился")
    if digest(bank) != FINAL_SHA:
        raise ValueError("Ожидался набор diverse v2")
    if manifest["selected"] == "neural":
        from actor.actor import Actor
        factory = lambda: Actor.load(HERE / "actor/frozen.pt")
        key = "actor/frozen.pt"
    else:
        key = "fit/frozen.json"
        weights = json.loads((HERE / key).read_bytes())["weights"]
        factory = lambda: Policy(weights)
    rows = []
    for name, family, level in load_bank(bank):
        agent, env = factory(), Environment(level)
        moves = []
        while env.status is Status.RUNNING:
            move = agent.choose(BlindView.observe(env.view))
            env.step(move)
            moves.append(str(MOVES.index(move)))
        rows.append(dict(name=name, family=family, status=env.status.name,
                         success=int(env.status is Status.SUCCESS), steps=env.steps,
                         refuels=env.refuels, repairs=env.repairs, moves="".join(moves)))
    result = dict(selected=manifest["selected"], manifest_hash=digest(sealed),
                  model_hash=file_hash(key), test_hash=FINAL_SHA, counts=counts(rows), rows=rows)
    save(output, result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("seal")
    freeze.add_argument("--out", type=Path, required=True)
    test = sub.add_parser("final")
    test.add_argument("--manifest", type=Path, required=True)
    test.add_argument("--bank", type=Path, required=True)
    test.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.command == "seal":
        seal(args.out)
    else:
        final(args.manifest, args.bank, args.out)
