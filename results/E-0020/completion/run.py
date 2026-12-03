"""C00–C03. Конечный список разрешённых данных задан именами и SHA байтов."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT / "results/E-0018"
sys.path[:0] = [str(ROOT), str(LEGACY)]
import numpy as np
import scipy
import torch
from maze.environment import Environment, Status
from maze.grid import destination, locations, wave
from maze.levels import Level
from policy_impl import BlindView, MOVES, PhysicalNet, encode

OUT = HERE / "runs"
HASHES = {"train": "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65",
          "dev": "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    path = LEGACY / "data" / (name + ".jsonl")
    expected = HASHES[name]
    if sha(path) != expected:
        raise ValueError(f"{name} SHA mismatch")
    cases = []
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        record = json.loads(row)
        lvl = Level.parse("\n".join([record["name"], f'{record["fuel"]} {record["health"]}',
                                     *record["grid"]]))
        cases.append((record["family"], lvl))
    if len(cases) != {"dev": 100, "train": 500}[name]:
        raise ValueError(f"{name} length")
    return cases


def finish(env, family, actions):
    return dict(name=env.level.title, family=family, status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps,
                refuels=env.refuels, repairs=env.repairs, moves="".join(map(str, actions)))


def trip(case, model, rng=None, ablate=False):
    family, level = case
    env = Environment(level)
    history, actions, rewards = [], [], []

    @lru_cache(maxsize=256)
    def decision(view):
        x, p = encode(view, ablate)
        with torch.inference_mode():
            logits = model(torch.from_numpy(x), torch.from_numpy(p))
            choice = logits.argmax().item()
            if rng is None:
                return x, p, choice, None
            prob = (logits / .75).softmax(-1).numpy().astype(np.float64)
        return x, p, choice, prob/prob.sum()

    while env.status is Status.RUNNING:
        x, p, choice, prob = decision(BlindView.observe(env.view))
        if rng is not None:
            choice = int(rng.choice(8, p=prob))
            history.append((x, p))
        f, r = env.refuels, env.repairs
        env.step(MOVES[choice])
        actions.append(choice)
        if rng is not None:
            rewards.append(-.002 + (env.status is Status.SUCCESS)
                           + .1 * (f == 0 < env.refuels) + .1 * (r == 0 < env.repairs))
    return finish(env, family, actions), history, actions, rewards


def checkpoint(path, model):
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def restored(path, device="cpu"):
    model = PhysicalNet().to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return model


def evaluate(cases, model, tag, ablate=False):
    outfile = OUT / (tag + "-dev.jsonl")
    if outfile.exists():
        raise FileExistsError(outfile)
    rows = []
    for case in cases:
        row, _, _, _ = trip(case, model, ablate=ablate)
        rows.append(row)
        append(outfile, row)
    stats = dict(success=sum(r["success"] for r in rows),
                 families={f: sum(r["success"] for r in rows if r["family"] == f)
                           for f in sorted({r["family"] for r in rows})},
                 statuses=dict(Counter(r["status"] for r in rows)))
    save(OUT / (tag + "-score.json"), stats)
    print(tag, stats, flush=True)
    return stats["success"]


def c00():
    torch.manual_seed(20361231)
    model = PhysicalNet().eval()
    checkpoint(OUT / "before.pt", model)
    evaluate(read("dev"), model, "C00")


def teacher_plan(level):
    """Метки и истинная карта живут только в сборщике C01 на train."""
    services = {p: sym for sym in "FR" for p in locations(level.grid, sym)}
    goal = level.goal
    targets = [goal, *services]
    fields = {p: {q: n for q, n, _ in wave(level.grid, [p])} for p in targets}
    f = [p for p in services if services[p] == "F"]
    r = [p for p in services if services[p] == "R"]
    paths = [[goal]] + [[p, goal] for p in services]
    paths += [[p, q, goal] for a, b in ((f, r), (r, f)) for p in a for q in b]

    def rank(path):
        pos = level.start
        f_dead, r_dead = level.fuel, level.health*2
        elapsed = deficit = 0
        for target in path:
            elapsed += fields[target][pos]
            deficit += max(0, elapsed - f_dead) + max(0, elapsed - r_dead)
            sym = services.get(target, "")
            if sym == "F":
                f_dead = elapsed + 100
                deficit += int(elapsed == r_dead)
            elif sym == "R":
                r_dead = elapsed + 200 - (elapsed % 2)
                deficit += int(elapsed == f_dead)
            pos = target
        return deficit, elapsed, len(path)
    return min(paths, key=rank), fields


def collect():
    rng = np.random.default_rng(20361232)
    xs, ps, ys = [], [], []
    for family, level in read("train"):
        env = Environment(level)
        path, fields = teacher_plan(level)
        i, moves = 0, []
        while env.status is Status.RUNNING:
            target = path[i]
            field = fields[target]
            distances = np.array([field.get(destination(level.grid, env.position, m), 1000000)
                                  for m in MOVES])
            labels = distances == distances.min()
            action = int(rng.choice(np.flatnonzero(labels)))
            x, p = encode(BlindView.observe(env.view))
            xs.append(x)
            ps.append(p)
            ys.append((labels/labels.sum()).astype(np.float32))
            moves.append(action)
            env.step(MOVES[action])
            if env.position == target:
                i += 1
        append(OUT / "C01-teacher.jsonl", dict(**finish(env, family, moves), waypoints=path))
    np.savez(OUT / "C01-labels.npz", features=np.stack(xs), prior=np.stack(ps), labels=np.stack(ys))
    print("C01 teacher decisions", len(xs), flush=True)


def supervise():
    torch.manual_seed(20361232)
    rng = np.random.default_rng(20361232)
    model = restored(OUT / "before.pt", "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    with np.load(OUT / "C01-labels.npz") as data:
        x, p, labels = (data[key] for key in ("features", "prior", "labels"))
    for epoch in range(1, 13):
        order = rng.permutation(len(x))
        total_loss = 0.
        for ix in range(0, len(x), 256):
            ids = order[ix:ix+256]
            xx, pp, yy = [torch.as_tensor(a[ids], device="cuda") for a in (x, p, labels)]
            logits = model(xx, pp)
            loss = -(yy * logits.log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ids)
        append(OUT / "C01-loss.jsonl", dict(epoch=epoch, ce=total_loss/len(x)))
        checkpoint(OUT / "C01-latest.pt", model)
    checkpoint(OUT / "supervised.pt", model)
    evaluate(read("dev"), model.cpu().eval(), "C01")


def param_sha(model):
    return hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes()
                                   for v in model.parameters())).hexdigest()


def reinforce():
    rng = np.random.default_rng(20361233)
    torch.manual_seed(20361233)
    train, dev = read("train"), read("dev")
    ids = rng.permutation(len(train))
    model = restored(OUT / "supervised.pt", "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.0001)
    best = -1
    for step in range(1, 25):
        policy = PhysicalNet()
        policy.load_state_dict(model.state_dict())
        xs, ps, actions, returns = [], [], [], []
        for i in ids[(step-1)*12:step*12]:
            row, obs, acts, rewards = trip(train[i], policy.eval(), rng)
            ret = np.empty(len(rewards), np.float32)
            accum = 0.
            for j in reversed(range(len(rewards))):
                accum = rewards[j] + .99*accum
                ret[j] = accum
            append(OUT / "C02-train.jsonl", dict(update=step, **row, rewards=rewards))
            xs.extend(x for x, _ in obs)
            ps.extend(p for _, p in obs)
            actions.extend(acts)
            returns.extend(ret)
        # Все вероятности пересчитываются одной замороженной версией до одного шага.
        x, p = np.stack(xs), np.stack(ps)
        ret = np.asarray(returns)
        advantages = (ret-ret.mean())/max(float(ret.std()), 1e-6)
        actions = np.asarray(actions)
        prev_sha = param_sha(model)
        old_weight = model.net[-1].weight.detach().clone()
        reward_grad = torch.zeros_like(old_weight)
        probe_x, probe_p = [torch.as_tensor(a[:64], device="cuda") for a in (x, p)]
        with torch.no_grad():
            probe_before = (model(probe_x, probe_p)/.75).softmax(-1)
        optimizer.zero_grad(set_to_none=True)
        for ix in range(0, len(x), 256):
            chunk = slice(ix, ix+256)
            xx, pp, aa, adv = [torch.as_tensor(a[chunk], device="cuda")
                               for a in (x, p, actions, advantages)]
            lp = (model(xx, pp)/.75).log_softmax(-1)
            log_action = lp.gather(1, aa.long().unsqueeze(1)).squeeze(1)
            entropy = -(lp.exp() * lp).sum(-1)
            policy_gradient_loss = -(adv * log_action).sum()/len(x)
            reward_grad += torch.autograd.grad(policy_gradient_loss, model.net[-1].weight,
                                               retain_graph=True)[0].detach()
            loss = policy_gradient_loss - .002*entropy.sum()/len(x)
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.).item()
        optimizer.step()
        norm = (model.net[-1].weight-old_weight).detach().norm().item()
        with torch.no_grad():
            prob_delta = ((model(probe_x, probe_p)/.75).softmax(-1)-probe_before).abs().max().item()
        append(OUT / "C02-updates.jsonl", dict(update=step, n=len(x), parameter_sha_before=prev_sha,
               parameter_sha_after=param_sha(model), physical_head_delta_l2=norm, grad_norm=grad,
               reward_only_head_grad_l2=reward_grad.norm().item(), probe_max_probability_delta=prob_delta,
               device=str(model.net[-1].weight.device), peak_bytes=torch.cuda.max_memory_allocated()))
        checkpoint(OUT / f"rl-{step:02}.pt", model)
        if step == 1:
            if not (model.net[-1].weight.is_cuda and prev_sha != param_sha(model)
                    and norm > 0 and reward_grad.norm().item() > 0 and prob_delta > 0):
                raise RuntimeError("Первое CUDA-обновление не подтвердило вклад RL в выбор ходов")
        if step in (8, 16, 24):
            tag = f"C02-{step:02}"
            score = evaluate(dev, restored(OUT / f"rl-{step:02}.pt").eval(), tag)
            if score > best:
                best = score
                shutil.copyfile(OUT / f"rl-{step:02}.pt", OUT / "frozen.pt")
                save(OUT / "selected.json", dict(dev=score, epoch=step, tag=tag,
                     policy_sha256=sha(HERE / "policy_impl.py"), weights_sha256=sha(OUT / "frozen.pt")))
        print("C02 update", step, len(x), flush=True)


def ablation():
    evaluate(read("dev"), restored(OUT / "frozen.pt").eval(), "C03", ablate=True)


def main():
    commands = {"C00": c00, "C01-data": collect, "C01-fit": supervise, "C02": reinforce,
                "C03": ablation}
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=commands)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    tag = args.run
    with (OUT / f"{tag}-started.json").open("x", encoding="utf-8") as f:
        json.dump(dict(start_time=time.time(), code=sha(HERE / "run.py"),
                       policy=sha(HERE / "policy_impl.py"), data=HASHES,
                       python=sys.version, torch=torch.__version__, scipy=scipy.__version__,
                       numpy=np.__version__), f)
    try:
        if tag in {"C01-fit", "C02"}:
            gpu = torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1., .8*1024**3/gpu.total_memory))
            save(OUT / f"{tag}-gpu.json", dict(device=gpu.name, total_memory=gpu.total_memory,
                                               max_allocator_bytes=int(.8*1024**3)))
        commands[tag]()
        save(OUT / f"{tag}-complete.json", dict(end_time=time.time()))
    except BaseException:
        save(OUT / f"{tag}-failed.json", dict(end_time=time.time(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
