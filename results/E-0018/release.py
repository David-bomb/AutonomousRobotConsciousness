"""Выбрать единственный контроллер по dev до доступа к итоговому банку."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from maze.environment import Environment, Status
from policy import BlindView, MOVES, Policy
from run import FINAL_SHA, HERE, counts, digest, load_bank, save


def file_hash(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def recount(base, actor):
    dev={name:(family,level) for name,family,level in load_bank(HERE/"data/dev.jsonl")}
    if len(dev)!=100:
        raise ValueError("Expected 100 distinct dev maps")
    history=json.loads((HERE/"fit/learning.json").read_bytes())
    if [r["epoch"] for r in history]!=list(range(1,13)):
        raise ValueError("Incomplete linear training history")
    checkpoints=history[2::3]
    for point in checkpoints:
        rows=json.loads((HERE/f"fit/dev-{point['epoch']:02}.json").read_bytes())
        if len(rows)!=100 or {r["name"] for r in rows}!=dev.keys():
            raise ValueError("Wrong linear dev cohort")
        for r in rows:
            family,level=dev[r["name"]]
            env=Environment(level)
            for c in r["moves"]:
                if c not in "01234567" or env.status is not Status.RUNNING:
                    raise ValueError("Invalid linear dev commands")
                env.step(MOVES[int(c)])
            if (env.status is Status.RUNNING or env.status.name!=r["status"]
                    or env.steps!=r["steps"] or r["success"]!=int(env.status is Status.SUCCESS)
                    or r["family"]!=family or env.repairs!=r["repairs"] or env.refuels!=r["refuels"]):
                raise ValueError("Linear dev record differs from the saved commands")
        if point["dev"]!=counts(rows):
            raise ValueError("Wrong linear dev score")
    best=max(checkpoints,key=lambda p:p["dev"]["success"])
    if any(best[k]!=base[k] for k in ("dev","epoch","weights")):
        raise ValueError("Wrong frozen linear checkpoint")

    # The neural log retained terminal outcomes, not actions.
    rounds=actor["dev_rounds"]
    if rounds!=[2,4,6]:
        raise ValueError("Wrong neural assessment schedule")
    logs=[json.loads(line) for line in (HERE/"actor/dev.jsonl").read_bytes().splitlines()]
    ranks={}
    for n in rounds:
        tag=f"rl{n}"
        rows=[v for v in logs if v["stage"]==tag]
        if (len(rows)!=100 or {v["level"] for v in rows}!=dev.keys()
                or any(v["family"]!=dev[v["level"]][0] or v["steps"]<=0
                       or v["status"] not in {"SUCCESS","BROKEN","EMPTY","LIMIT"} for v in rows)):
            raise ValueError(f"Wrong neural dev cohort at {tag}")
        wins=[r for r in rows if r["status"]=="SUCCESS"]
        steps=sum(r["steps"] for r in wins)
        summary=dict(success=len(wins),n=len(rows),successful_steps=steps,outcomes=Counter(r["status"] for r in rows))
        if actor["dev"][tag]!=summary:
            raise ValueError(f"Neural dev score differs from the saved records at {tag}")
        ranks[n]=(len(wins),-steps)
    chosen=max(rounds,key=ranks.get)
    if actor["frozen_round"]!=chosen or file_hash(f"actor/rl{chosen}.pt")!=actor["frozen_sha256"]:
        raise ValueError("Wrong frozen neural checkpoint")
    return dict(linear=best["dev"]["success"],neural=ranks[chosen][0])


def decision():
    base = json.loads((HERE / "fit/frozen.json").read_bytes())
    actor = json.loads((HERE / "actor/summary.json").read_bytes())
    chosen_round = actor["frozen_round"]
    scores = recount(base, actor)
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
    files+=("fit/learning.json","actor/dev.jsonl",f"actor/rl{chosen_round}.pt",
            *(f"fit/dev-{n:02}.json" for n in (3,6,9,12)))
    return dict(selected=selected, dev=scores, epoch=base["epoch"], neural_round=chosen_round,
                sha256={s: file_hash(s) for s in files})


def seal(output):
    save(output, decision())


def verified_seal(sealed):
    manifest=json.loads(sealed.read_bytes())
    expected=decision()
    legacy=json.loads((HERE/"seal-revision.json").read_bytes())
    if hashlib.sha256(sealed.read_bytes()).hexdigest()==legacy["original"]:
        if file_hash("release.py")!=legacy["after"]:
            raise ValueError("Unregistered release verifier")
        # Compare all fields of the old, byte-pinned seal under its original file list.
        expected["sha256"]={k:expected["sha256"][k] for k in manifest["sha256"]}
        expected["sha256"]["release.py"]=legacy["before"]
    if manifest!=expected:
        raise ValueError("Состав замороженного решения изменился")
    return manifest


def final(sealed, bank, output):
    manifest=verified_seal(sealed)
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
