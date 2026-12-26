"""Fresh period-two train trajectories for the archived ExitNet and Safety heads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
import json
import random

import numpy as np
import torch
from maze.environment import Environment, Status
from maze.frontier_reserve import ReserveFrontier
from maze.interface import Move

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "E-0016"
CACHE = HERE / "cache"
DATA = import_module("results.E-0016.data")
PRIORS = import_module("results.E-0016.priors")
SEQ = import_module("results.E-0016.sequence.model")
ALT = import_module("results.E-0016.sequence.alt_model")
BELIEF = import_module("results.E-0016.sequence.belief.features")
Teacher = import_module("results.RL-2steps.shared.teacher").Teacher
MOVES = tuple(Move)


def env2(level):
    return Environment(level, health_period=2)


def geometry_tables():
    CACHE.mkdir(exist_ok=True)
    source = DATA.rows(EXP / "sequence/train.jsonl")
    prior = PRIORS.fit_prior(DATA.rows(EXP / "data/train.jsonl"))
    families = ("corridors", "branching", "rooms", "loops")
    tables = np.stack([PRIORS.fit_prior([r for r in source if r["family"] == f]) for f in families])
    np.save(CACHE / "prior.npy", prior)
    np.save(CACHE / "tables.npy", tables)


def clean_actions(row, teacher):
    """Generate a partially observed survey with train-only recovery; erase even detours."""
    env = env2(DATA.level(row))
    rng = random.Random(int(row["geometry"][:12], 16))
    guide = ReserveFrontier()
    history, groups, actions = [], defaultdict(list), []
    stalled, rescue = 0, False
    while env.status == Status.RUNNING and env.steps < 520:
        v = env.view
        best, viable = teacher.labels(env)
        if not best.any():
            raise ValueError(("unreachable demonstration", row["name"], env.steps))
        move = MOVES.index(guide.choose(v))
        rescue = rescue or stalled >= 16
        if rescue or not viable[move]:
            move = int(rng.choice(np.flatnonzero(best)))
        key = (v.position, v.memory, env.steps % 2)
        groups[key].append(env.steps)
        history.append((key, env.fuel, env.health))
        actions.append(move)
        env.step(MOVES[move])
        stalled = stalled + 1 if env.view.memory == v.memory else 0
        rescue = rescue and stalled > 0
    end = env.status
    env.reset()
    kept, i = [], 0
    while i < len(actions):
        key, f, h = history[i]
        assert (env.position, env.view.memory, env.steps % 2) == key and env.fuel >= f and env.health >= h
        j = next(t for t in reversed(groups[key]) if t >= i and history[t][1] <= f and history[t][2] <= h)
        kept.append(actions[j])
        env.step(MOVES[kept[-1]])
        i = j + 1
    assert end != Status.SUCCESS or end == env.status
    return kept


def init(mode):
    global prior, tables, predictor
    torch.set_num_threads(1)
    prior = np.load(CACHE / "prior.npy").tobytes()
    tables = np.load(CACHE / "tables.npy").tobytes()
    predictor = None
    if mode == "safety":
        predictor = ALT.ExitNet().eval().requires_grad_(False)
        predictor.load_state_dict(torch.load(HERE / "exit.pt", map_location="cpu", weights_only=True))


@torch.inference_mode()
def observe(row, mode):
    env = env2(DATA.level(row))
    teacher = Teacher(env.level)
    seed = int(row["geometry"][:12], 16)
    rng = random.Random(seed)
    replay = clean_actions(row, teacher) if mode == "clean" else None
    cap = len(replay) if replay is not None else 280 if mode == "safety" else 180
    samples, events, kept_steps, seen = [], [], [], set()
    stalled = 0
    while env.status == Status.RUNNING and env.steps < cap:
        v = env.view
        best, viable = teacher.labels(env)
        x, legal = SEQ.encode(v, prior)
        extra = ALT.exits(v, prior)
        raw_slack = [v.fuel-v.fuel_distance, v.health-v.repair_distance]
        grad = teacher.gradients(env)
        if v.health < v.fuel:
            grad = grad[:, ::-1]
            raw_slack.reverse()
        record = v not in seen
        default = -1
        if mode == "safety":
            score = predictor.full(*(torch.from_numpy(z[None]) for z in (x, extra, legal)))[0]
            default = int(score.argmax())
            assert viable.any()
            a = default
            if not viable[a] or stalled >= 14:
                a = int(rng.choice(np.flatnonzero(best)))
            elif rng.random() < .03:
                a = int(rng.choice(np.flatnonzero(viable)))
            record = record and legal.sum() > 1 and ((legal & ~viable).any() or min(raw_slack) <= 7 or rng.random() < .3)
        elif replay is not None:
            a = replay[env.steps]
        else:
            p = rng.random()
            options = legal if p < .035 or not best.any() else viable if p < .24 else best
            a = int(rng.choice(np.flatnonzero(options)))
        if record:
            features = dict(x=x.astype(np.float16), legal=legal, exits=extra.astype(np.float16), gradient=grad.copy(),
                            slack=np.array(raw_slack, np.int16), best=best, viable=viable,
                            partial=a if replay is not None and viable[a] else -1)
            if mode == "safety":
                features.update(walk=BELIEF.features(v, tables).astype(np.float16), default=default)
            samples.append(features)
            kept_steps.append(env.steps)
            seen.add(v)
        old = (env.refuels, env.repairs)
        stage = int(old[0] > 0) + int(old[1] > 0)
        env.step(MOVES[a])
        service = "F" if env.refuels > old[0] else "R" if env.repairs > old[1] else "B" if env.status == Status.SUCCESS else ""
        events.append((stage, v.health < v.fuel, service))
        stalled = stalled + 1 if env.view.memory == v.memory else 0
    if replay is not None:
        target = "B"
        by_step = {}
        for i in reversed(range(len(events))):
            stage, swap, event = events[i]
            target = event or target
            by_step[i] = (stage, 0 if target == "B" else 1 if (target == "R") == swap else 2)
        counts = Counter(by_step[i][0] for i in kept_steps)
        for rec, i in zip(samples, kept_steps, strict=True):
            stage, kind = by_step[i]
            rec["target"] = kind
            rec["weight"] = (env.status == Status.SUCCESS) / (len(counts)*counts[stage])
    teacher.remaining.cache_clear()
    receipt = dict(map=row["name"], outcome=env.status.name, steps=env.steps, examples=len(samples))
    if replay is not None:
        receipt["actions"] = "".join(map(str, replay))
    return samples, receipt


def chunk(job):
    mode, start, rows = job
    output = CACHE / f"{mode}-{start:04d}.npz"
    receipt = output.with_suffix(".json")
    if output.exists() and receipt.exists():
        return
    samples, meta = [], []
    for row in rows:
        records, trial = observe(row, mode)
        samples.extend(records)
        meta.append(trial)
    with output.with_suffix(".building").open("wb") as stream:
        np.savez_compressed(stream, **{k: np.stack([r[k] for r in samples]) for k in samples[0]})
    output.with_suffix(".building").replace(output)
    DATA.save(receipt, meta)


def collect(mode, workers):
    bank = DATA.rows(EXP / "sequence/train.jsonl")
    selected = {"regular": bank[:600], "clean": bank[:400], "safety": bank[400:800]}[mode]
    jobs = [(mode, i, selected[i:i+10]) for i in range(0,len(selected),10)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(mode,)) as pool:
        for n, _ in enumerate(pool.map(chunk, jobs), 1):
            if n % 5 == 0:
                print(mode, n*10, "/", len(selected), flush=True)
    summary = [v for f in sorted(CACHE.glob(mode+"-*.json")) for v in DATA.read(f)]
    assert [s["map"] for s in summary] == [r["name"] for r in selected]
    DATA.save(HERE / (mode+"-collection.json"), dict(maps=summary, examples=sum(r["examples"] for r in summary)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tables", "regular", "clean", "safety"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "tables":
        geometry_tables()
    else:
        collect(args.phase, args.workers)
