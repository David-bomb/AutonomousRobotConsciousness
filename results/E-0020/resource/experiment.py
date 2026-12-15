"""Runs only predeclared E-0018 train/dev phases. No dataset argument or test default."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from policy_impl import BlindView, MOVES, Network, Policy, ROOT
from maze.environment import Environment, Status
from maze.levels import Level

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DATA = ROOT / "results/E-0018/data"
HASHES = {"train": "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65",
          "dev": "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
SOURCES = {"R00": None, "R00A": None, "R01P": None, "R01D": ("R01P", 2),
           "R02T": ("R01P", 2), "R02D4": ("R02T", 4), "R02D8": ("R02T", 8)}
UNIT_SEED = 203101
TRAIN = {"R01P": (203102, 2, 4, 2), "R02T": (203103, 8, 6, 3)}


def save(path, obj):
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)


def append(path, obj):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bank(split):
    path = DATA / (split + ".jsonl")
    if digest(path) != HASHES[split]:
        raise ValueError(f"{split} hash mismatch")
    bank = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        name, family = row["name"], row["family"]
        if not name.startswith("e18-" + split + "-") or name in bank:
            raise ValueError(f"Unexpected {split} name")
        level = Level.parse("\n".join([name, f'{row["fuel"]} {row["health"]}', *row["grid"]]))
        bank[name] = (family, level)
    if len(bank) != {"train": 500, "dev": 100}[split]:
        raise ValueError(f"{split} count mismatch")
    return bank


def encode_view(view):
    out = asdict(view)
    out["last_move"] = None if view.last_move is None else MOVES.index(view.last_move)
    return out


def decode_view(row):
    row = dict(row)
    for k in ("memory", "window", "position"):
        row[k] = tuple(row[k])
    if row["last_move"] is not None:
        row["last_move"] = MOVES[row["last_move"]]
    return BlindView(**row)


def episode(case, vector, ablate, capture):
    family, level = case
    with torch.inference_mode():
        network = Network()
        vector_to_parameters(torch.from_numpy(vector), network.parameters())
        actor = Policy(network, ablate=ablate)
    # Pure memoization in the measurement harness; the policy itself has no registers.
    def compute(view):
        scores, proof = actor.logits(view)
        return int(scores.argmax()), proof

    choose = lru_cache(maxsize=256)(compute)
    env = Environment(level)
    trace, events, positives = [], [], [0, 0]
    panel = {}
    initial = max(abs(env.view.dx), abs(env.view.dy))
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        i, proof = choose(view)
        if capture and len(panel) < 128 and view not in panel:
            panel[view] = None
        for k, count in enumerate((env.refuels, env.repairs)):
            positives[k] += int(proof[k])
            if proof[k] and not count:
                raise ValueError(f"Incorrect service proof {level.title} {env.steps} {k} {view}")
        old = env.refuels, env.repairs
        env.step(MOVES[i])
        trace.append(str(i))
        if old != (env.refuels, env.repairs):
            events.append([env.steps, "F" if env.refuels > old[0] else "R", *env.position])
    end = max(abs(env.view.dx), abs(env.view.dy))
    success = int(env.status is Status.SUCCESS)
    progress = float(np.clip((initial - end) / max(initial, 1), -1, 1))
    reward = (success + .08 * progress + .015 * (int(env.refuels > 0) + int(env.repairs > 0))
              - .0001 * min(env.steps, 200))
    return dict(name=level.title, family=family, status=env.status.name, success=success,
                steps=env.steps, moves="".join(trace), services=events, refuels=env.refuels,
                repairs=env.repairs, positive_proofs=positives, reward=reward), list(panel)


def setup_worker(split):
    global BANK
    torch.set_num_threads(1)
    BANK = load_bank(split)


def worker(task):
    tags, names, vector, ablate, capture = task
    rows, views = [], []
    for name in names:
        row, panel = episode(BANK[name], vector, ablate, capture and len(views) < 128)
        rows.append(dict(**tags, **row))
        views.extend(panel)
    return rows, views


def result_counts(rows):
    families = sorted({row["family"] for row in rows})
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                families={f: sum(r["success"] for r in rows if r["family"] == f) for f in families},
                reasons=dict(Counter(r["status"] for r in rows)))


def check_panel(views, before, after):
    actors = [Policy(Network()), Policy(Network())]
    with torch.inference_mode():
        for actor, vector in zip(actors, (before, after)):
            vector_to_parameters(torch.from_numpy(vector), actor.network.parameters())
    deltas, changed = [], 0
    for view in views:
        a, b = [actor.logits(view)[0] for actor in actors]
        changed += int(a.argmax() != b.argmax())
        legal = (a > -1.e5) & (b > -1.e5)
        deltas.append(float(np.abs(a[legal] - b[legal]).max()))
    return dict(n=len(views), changed_argmax=changed, changed_logits=sum(d > 1.e-7 for d in deltas),
                max_abs_delta=max(deltas))


def train(run, bank, net, pool, out, meta):
    seed, rounds, pairs, batch_size = TRAIN[run]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.reset_peak_memory_stats()
    net = net.to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=.035)
    sigma = .16
    by_family = defaultdict(list)
    for name, (family, _) in bank.items():
        by_family[family].append(name)
    families, deck = sorted(by_family), []

    def draw_names():
        names = []
        for _ in range(batch_size):
            if not deck:
                deck.extend(rng.permutation(families))
            names.append(str(rng.choice(by_family[deck.pop()])))
        return names

    base = parameters_to_vector(net.parameters()).detach().cpu().numpy().copy()
    panel = []
    if run == "R02T":
        panel = [decode_view(row) for row in json.loads((RUNS / "R01P/panel.json").read_text())]
    meta["device"] = torch.cuda.get_device_name()
    meta["parameter_devices"] = sorted({str(p.device) for p in net.parameters()})
    save(out / "manifest.json", meta)
    for iteration in range(1, rounds + 1):
        mean = parameters_to_vector(net.parameters())
        noise = torch.randn((pairs, mean.numel()), generator=gen, device=mean.device)
        torch.save(noise.cpu(), out / f"noise-{iteration:02}.pt")
        tasks = []
        for pair in range(pairs):
            names = draw_names()
            for sign in (1, -1):
                perturbed = (mean.detach() + sign * sigma * noise[pair]).cpu().numpy()
                tags = dict(iteration=iteration, pair=pair, sign=sign)
                capture = run == "R01P" and iteration == 1 and sign == 1
                tasks.append((tags, names, perturbed, False, capture))
        all_rows, returns, collected = [], [], {}
        for rows, views in pool.map(worker, tasks):
            for row in rows:
                append(out / "episodes.jsonl", row)
            all_rows.extend(rows)
            returns.append(np.mean([r["reward"] for r in rows]))
            for view in views:
                if len(collected) < 128:
                    collected[view] = None
        if run == "R01P" and iteration == 1:
            panel = list(collected)
            save(out / "panel.json", [encode_view(v) for v in panel])
        returns = np.asarray(returns).reshape(pairs, 2)
        differences = torch.tensor(returns[:, 0] - returns[:, 1], device=mean.device,
                                   dtype=mean.dtype)
        direction = (noise * differences[:, None]).mean(dim=0) / (2 * sigma)
        optimizer.zero_grad()
        loss = -(mean * direction).sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        current = parameters_to_vector(net.parameters()).detach().cpu().numpy()
        metrics = dict(iteration=iteration, returns=returns.tolist(), grad_norm=float(norm),
                       delta_l2=float(np.linalg.norm(current - base)),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(), **result_counts(all_rows))
        if iteration == 1:
            metrics["first_update_panel"] = check_panel(panel, base, current)
        append(out / "updates.jsonl", metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["peak_reserved_bytes"] > 1024**3:
            raise RuntimeError("CUDA peak reserved memory above 1 GiB")
        if iteration == 1 and (metrics["delta_l2"] == 0 or not metrics["first_update_panel"]["changed_logits"]):
            raise RuntimeError("First update did not change parameters and physical logits")
        if iteration in ({2} if run == "R01P" else {4, 8}):
            torch.save({k: p.cpu() for k, p in net.state_dict().items()}, out / f"step-{iteration}.pt")
            check = check_panel(panel, base, current)
            save(out / f"panel-{iteration}.json", check)
            if metrics["delta_l2"] == 0 or check["changed_logits"] == 0:
                raise RuntimeError("No demonstrated physical logit or parameter change")
    return dict(rounds=rounds, episodes=rounds * pairs * batch_size * 2)


def run_phase(run, workers):
    out = RUNS / run
    out.mkdir(exist_ok=False, parents=True)
    split = "train" if run in TRAIN else "dev"
    begin = time.monotonic()
    try:
        bank = load_bank(split)
        torch.set_num_threads(1)
        torch.manual_seed(UNIT_SEED)
        net = Network()
        source = SOURCES[run]
        if source:
            source_path = RUNS / source[0] / f"step-{source[1]}.pt"
            net.load_state_dict(torch.load(source_path, weights_only=True, map_location="cpu"))
        torch.save(net.state_dict(), out / "initial.pt")
        files = [HERE / "policy_impl.py", HERE / "experiment.py", HERE / "protocol.md",
                 ROOT / "results/E-0018/policy.py",
                 *(ROOT / "maze" / f for f in ("interface.py", "environment.py", "levels.py",
                                                "memory.py", "grid.py"))]
        meta = dict(id=run, split=split, dataset=HASHES[split], source=source,
                    initial_sha256=digest(out / "initial.pt"), workers=workers, python=sys.version,
                    torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                    seed=TRAIN[run][0] if run in TRAIN else UNIT_SEED,
                    code={str(p.relative_to(ROOT)): digest(p) for p in files})
        if source:
            meta["source_sha256"] = digest(source_path)
        save(out / "manifest.json", meta)
        with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker, initargs=(split,)) as pool:
            if run in TRAIN:
                summary = train(run, bank, net, pool, out, meta)
            else:
                vec = parameters_to_vector(net.parameters()).detach().numpy()
                tasks = [({}, [name], vec, run == "R00A", False) for name in bank]
                all_rows = []
                for rows, _ in pool.map(worker, tasks):
                    append(out / "episodes.jsonl", rows[0])
                    all_rows += rows
                summary = result_counts(all_rows)
        summary["seconds"] = time.monotonic() - begin
        summary["artifacts"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
        save(out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=SOURCES)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    run_phase(args.run, args.workers)
