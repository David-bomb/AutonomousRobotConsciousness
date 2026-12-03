"""K00–K03. Development banks are explicit and hashed before use."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network, N_FEATURES
import numpy as np
import torch


RUNS = HERE / "runs"
BANKS = {
    "train": (ROOT / "results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev": (ROOT / "results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
}
BASE = ROOT / "results/E-0021/conditional/runs/dagger-frozen.pt"
BASE_SHA = "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
SIGMA = .45


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(key):
    path, expected = BANKS[key]
    if digest(path) != expected:
        raise ValueError(f"{key} hash mismatch")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def initial():
    if digest(BASE) != BASE_SHA:
        raise ValueError("G05 hash mismatch")
    model = Network()
    model.guard.load_state_dict(torch.load(BASE, weights_only=True, map_location="cpu"))
    return model.eval()


def environment(row):
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    return Environment(level)


@torch.no_grad()
def trip(env, encoder, model, base_weights, noises=None, sign=0, stepwise=False):
    env.reset()
    moves = []
    panel = []
    while env.status is Status.RUNNING:
        args = encoder.encode(BlindView.observe(env.view))
        if sign:
            eps = noises[env.steps] if stepwise else noises[0]
            weight = base_weights + (sign * SIGMA) * eps
        else:
            weight = base_weights
        action = int(model(*args, weights=weight).argmax())
        if len(panel) < 8 and torch.unique(args[2][args[1] > -999]).numel() > 1:
            panel.append(tuple(t.numpy() for t in args))
        moves.append(str(action))
        env.step(MOVES[action])
    return dict(moves="".join(moves), steps=env.steps, status=env.status.name,
                success=int(env.status is Status.SUCCESS)), panel


def worker_init():
    global local_model
    torch.set_num_threads(1)
    local_model = initial()


def noise_for(update, direction, steps):
    seed = np.random.SeedSequence([37001, 2, update, direction])
    gen = np.random.default_rng(seed)
    return torch.from_numpy(gen.standard_normal((steps, N_FEATURES), dtype=np.float32))


def paired(job):
    row, update, vector, stepwise = job
    env = environment(row)
    encoder = Encoder(local_model.guard)
    baseline = torch.zeros(N_FEATURES)
    weights = torch.from_numpy(vector)
    control, panel = trip(env, encoder, local_model, baseline) if stepwise else (None, [])
    records = []
    terms = []
    for direction in range(4):
        noise = noise_for(update, direction, env.limit if stepwise else 1)
        plus, examples = trip(env, encoder, local_model, weights, noise, 1, stepwise)
        if len(panel) < 8:
            panel.extend(examples[:8-len(panel)])
        minus, _ = trip(env, encoder, local_model, weights, noise, -1, stepwise)
        records.append(dict(direction=direction, plus=plus, minus=minus))
        if stepwise:
            plus_term = (plus["success"] - control["success"]) * noise[:plus["steps"]].sum(0)
            minus_term = (minus["success"] - control["success"]) * noise[:minus["steps"]].sum(0)
            terms.append((plus_term - minus_term).numpy())
        else:
            terms.append(((plus["success"] - minus["success"]) * noise[0]).numpy())
    return dict(name=row["name"], family=row["family"], control=control, pairs=records), terms, panel


def dev_one(job):
    row, vector = job
    result, _ = trip(environment(row), Encoder(local_model.guard), local_model, torch.from_numpy(vector))
    return dict(name=row["name"], family=row["family"], **result)


def evaluate(pool, net, tag, out):
    data = rows("dev")
    head = net.head.weight.detach().cpu().numpy()[0]
    outcomes = list(pool.map(dev_one, [(r, head) for r in data]))
    for result in outcomes:
        append(out / f"{tag}.jsonl", result)
    score = sum(r["success"] for r in outcomes)
    length = sum(r["steps"] for r in outcomes if r["success"])
    append(out / "scores.jsonl", dict(tag=tag, score=score, successful_steps=length,
           families=dict(Counter(r["family"] for r in outcomes if r["success"])),
           reasons=dict(Counter(r["status"] for r in outcomes))))
    if tag == "initial":
        source = ROOT / "results/E-0021/conditional/runs/G05-u12-dev.jsonl"
        ref = {r["name"]: r for r in (json.loads(s) for s in source.read_text(encoding="utf-8").splitlines())}
        differences = [r["name"] for r in outcomes if any(r[k] != ref[r["name"]][k] for k in ("status", "moves"))]
        write(out / "baseline-check.json", dict(maps=len(data), differences=differences))
        if differences:
            raise RuntimeError("initial policy differs from G05")
    return score, -length


def train(pool, net, opt, start, end, out, *, stepwise, pilot):
    data = rows("train")
    groups = {name: [r for r in data if r["family"] == name] for name in sorted({r["family"] for r in data})}
    for update in range(start, end+1):
        rng = np.random.default_rng(np.random.SeedSequence([37001, 1, update]))
        names = list(groups)[(update-1) % 2::2]
        batch = [groups[name][int(rng.integers(len(groups[name])))] for name in names]
        before = net.head.weight.detach().clone()
        vector = before.cpu().numpy()[0]
        terms, panel = [], []
        differing = 0
        for result, map_terms, examples in pool.map(paired, [(r, update, vector, stepwise) for r in batch]):
            differing += sum(v["plus"]["success"] != v["minus"]["success"] for v in result["pairs"])
            append(out / "trips.jsonl", dict(update=update, **result))
            terms.extend(map_terms)
            panel.extend(examples)
        grad = torch.as_tensor(np.stack(terms), device="cuda").mean(0) / (2 * SIGMA)
        opt.zero_grad()
        loss = -(net.head.weight[0] * grad.detach()).sum()
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1.))
        opt.step()
        with torch.no_grad():
            dw = float((net.head.weight - before).abs().max())
            delta, flips, ids = 0., 0, []
            if panel:
                args = [torch.as_tensor(np.stack(v), device="cuda") for v in zip(*panel)]
                old = net(*args, weights=before[0])
                new = net(*args)
                delta = float((old.softmax(-1) - new.softmax(-1)).abs().max())
                flips = int((old.argmax(-1) != new.argmax(-1)).sum())
                ids = [hashlib.sha256(b"".join(v.tobytes() for v in entry)).hexdigest() for entry in panel]
        append(out / "updates.jsonl", dict(update=update, differing_pairs=differing, norm=norm, weights=dw,
               physical_probabilities=delta, changed_commands=flips, panel_inputs=ids, device="cuda",
               gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_reserved()))
        if update in (20, 50, 100):
            torch.save(net.state_dict(), out / f"head-{update:03}.pt")
        if pilot and differing and delta > 0 and dw > 0:
            break
        if pilot and update == end:
            raise RuntimeError("pilot did not meet preregistered checks")
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), update=update), out / "resume.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=("K00","K01P","K01S","K02P","K02S","K03P","K03S"))
    parser.add_argument("--workers", type=int, default=3)
    arg = parser.parse_args()
    tag = arg.tag
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=False)
    write(out / "inputs.json", dict(tag=tag, time=time.time(), workers=arg.workers, sigma=SIGMA,
          seed=37001, base_sha=BASE_SHA, banks={k: v[1] for k,v in BANKS.items()},
          code={p.name:digest(p) for p in HERE.glob("*.py")}))
    torch.set_num_threads(1)
    net = initial()
    with ProcessPoolExecutor(max_workers=arg.workers, initializer=worker_init) as pool:
        if tag == "K00":
            torch.save(net.state_dict(), out / "initial.pt")
            evaluate(pool, net, "initial", out)
        elif tag[:3] in ("K01","K02"):
            pilot = tag[:3] == "K01"
            net.head.cuda()
            opt = torch.optim.Adam(net.head.parameters(), lr=.035)
            start = 1
            if not pilot:
                src = RUNS / ("K01"+tag[-1]) / "resume.pt"
                state = torch.load(src, map_location="cpu", weights_only=True)
                net.load_state_dict(state["net"])
                opt.load_state_dict(state["opt"])
                start = state["update"] + 1
            train(pool, net, opt, start, 5 if pilot else 100, out, stepwise=tag[-1]=="S", pilot=pilot)
        else:
            best = None
            for u in (20, 50, 100):
                path = RUNS / ("K02"+tag[-1]) / f"head-{u:03}.pt"
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                score = evaluate(pool, net, f"head-{u:03}", out)
                if best is None or score > best:
                    best = score
                    (out / "frozen.pt").write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
