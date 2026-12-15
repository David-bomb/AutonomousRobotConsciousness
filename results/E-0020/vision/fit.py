"""Registered J01s and J02 on T00, with fixed deterministic E-0018 dev controls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = HERE / "runs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/E-0018"))
from policy_impl import Encoder, Network, Policy, load_initial
from policy import MOVES, BlindView
from maze.environment import Environment, Status
from maze.levels import Level

T00 = (HERE.parent / "train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea")
DEV = (ROOT / "results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
BASE = (HERE.parent / "itinerary/runs/I02/frozen.pt", "2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695")
INPUTS = ("local", "global_grid", "scalars", "route", "prior")
KEYS = (*INPUTS, "action", "aux", "serviced")
SHAPES = ((25, 25), (33, 33), (12,), (8, 3, 15), (8, 3), (8,), (3, 8), (2,))
LIMIT = 1024**3


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(source):
    path, expected = source
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    return path


def bank(source):
    return [json.loads(line) for line in checked(source).read_text(encoding="utf-8-sig").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def log(out, name, data):
    with (out / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def memory():
    reserved = torch.cuda.max_memory_reserved()
    if reserved > LIMIT:
        raise RuntimeError(f"PyTorch CUDA peak reserved {reserved} > 1 GiB")
    return dict(allocated=torch.cuda.max_memory_allocated(), reserved=reserved)


def transformed_vector(dx, dy, k, mirrored):
    for _ in range(k):
        dx, dy = dy, -dx
    return (-dx if mirrored else dx), dy


def augment(batch, sym):
    k, mirrored = sym % 4, sym >= 4
    offsets = [m.value for m in MOVES]
    new_indices = [offsets.index(transformed_vector(dx, dy, k, mirrored)) for dx, dy in offsets]
    old_indices = np.argsort(new_indices)
    data = dict(batch)
    for key in ("local", "global_grid"):
        canvas = np.rot90(batch[key], k, axes=(-2, -1))
        data[key] = np.flip(canvas, axis=-1) if mirrored else canvas
    data["scalars"] = batch["scalars"].copy()
    for ix in (0, 6):
        dx, dy = transformed_vector(batch["scalars"][:, ix], batch["scalars"][:, ix+1], k, mirrored)
        data["scalars"][:, ix], data["scalars"][:, ix+1] = dx, dy
    if k % 2:
        data["scalars"][:, 10:12] = batch["scalars"][:, [11, 10]]
    for key in ("route", "prior", "action"):
        data[key] = batch[key][:, old_indices]
    data["aux"] = batch["aux"][:, :, old_indices]
    return data


def check_d4():
    """Single asymmetric basis example for every old action and each element of D4."""
    for old, (dx, dy) in enumerate(m.value for m in MOVES):
        src = {key: np.zeros((1, *shape), np.float32) for key, shape in zip(KEYS, SHAPES)}
        src["local"][0, 12+dy, 12+dx] = 4
        src["global_grid"][0, 16+dy, 16+dx] = 4
        src["action"][0, old] = src["aux"][0, 2, old] = 1
        src["route"][0, old, 2, 0] = src["prior"][0, old, 2] = 7
        src["scalars"][0, [0, 1, 6, 7, 10, 11]] = (dx, dy, dx, dy, 3, 5)
        for sym in range(8):
            out = augment(src, sym)
            a = int(out["action"][0].argmax())
            dy2, dx2 = np.argwhere(out["local"][0] == 4)[0] - 12
            assert MOVES[a].value == (dx2, dy2)
            assert tuple(np.argwhere(out["global_grid"][0] == 4)[0] - 16) == (dy2, dx2)
            assert out["aux"][0, 2, a] == out["action"].sum() == 1
            assert out["route"][0, a, 2, 0] == out["prior"][0, a, 2] == 7
            assert tuple(out["scalars"][0, :2]) == tuple(out["scalars"][0, 6:8]) == (dx2, dy2)
            assert tuple(out["scalars"][0, 10:]) == ((5, 3) if sym % 2 else (3, 5))


def tensor_array(key, array):
    dtype = torch.long if key in ("local", "global_grid") else torch.float32
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device="cuda")


def from_encodings(encodings):
    return [tensor_array(k, np.stack(values)) for k, values in zip(INPUTS, zip(*encodings))]


def state_digest(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def restore(path):
    net = Network()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net


def teacher_data(out):
    folder = RUNS / "J01t"
    ready = json.loads((folder / "ready.json").read_text(encoding="utf-8"))
    if ready["bank_sha256"] != T00[1] or sum(r["maps"] for r in ready["shards"]) != 1000:
        raise ValueError("J01t training bank or map count differs")
    parts = sorted(folder.glob("shard-*.npz"))
    declared = {r["file"]: r for r in ready["shards"]}
    if set(declared) != {p.name for p in parts} or len(declared) != len(ready["shards"]):
        raise ValueError("J01t shard inventory differs")
    arrays = defaultdict(list)
    manifest = []
    for path in parts:
        actual = sha(path)
        if actual != declared[path.name]["sha256"]:
            raise ValueError(f"{path.name} hash mismatch")
        with np.load(path, allow_pickle=False) as shard:
            count = len(shard["action"])
            if count != declared[path.name]["samples"]:
                raise ValueError(f"{path.name} sample count mismatch")
            for key, shape in zip(KEYS, SHAPES):
                a = shard[key]
                if a.shape != (count, *shape) or not np.isfinite(a).all():
                    raise ValueError(f"Malformed {path.name} {key}: {a.shape}")
                arrays[key].append(a)
        manifest.append(dict(file=path.name, rows=count, sha256=actual))
    result = {key: np.concatenate(rows) for key, rows in arrays.items()}
    if len(result["action"]) != ready["n"]:
        raise ValueError("J01t total sample count mismatch")
    if np.any(result["action"] < 0) or not np.allclose(result["action"].sum(axis=-1), 1, atol=.002):
        raise ValueError("Action target must be a probability distribution")
    if not np.isin(result["serviced"], (0, 1)).all():
        raise ValueError("Bad service targets")
    for k in ("local", "global_grid"):
        if np.min(result[k]) < 0 or np.max(result[k]) > 6:
            raise ValueError("Bad category")
    save(out / "shards.json", manifest)
    return result


def soft_label_loss(logits, weights):
    mass = weights.sum(dim=-1)
    normalized = weights / mass.clamp_min(1.e-12).unsqueeze(-1)
    logp = logits.log_softmax(-1).masked_fill(weights == 0, 0.)
    return -(normalized * logp).sum() / (mass > 0).sum().clamp_min(1)


def losses(net, batch):
    inputs = [tensor_array(key, batch[key]) for key in INPUTS]
    logits, aux, service = net(*inputs)
    actions = soft_label_loss(logits, tensor_array("action", batch["action"]))
    hints = soft_label_loss(aux, tensor_array("aux", batch["aux"]))
    visits = F.binary_cross_entropy_with_logits(service, tensor_array("serviced", batch["serviced"]))
    return actions + .25*hints + .1*visits, (actions.detach(), hints.detach(), visits.detach())


def setup_eval():
    torch.set_num_threads(1)


def dev_episode(task):
    row, path = task
    net = restore(path).eval()
    policy = lru_cache(maxsize=256)(Policy(net))
    env = environment(row)
    commands = []
    while env.status is Status.RUNNING:
        move = policy(BlindView.observe(env.view))
        env.step(move)
        commands.append(str(MOVES.index(move)))
    return dict(name=row["name"], family=row["family"], status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps, repairs=env.repairs,
                refuels=env.refuels, moves="".join(commands))


def evaluate(out, tag, epoch, net, best, pool):
    path = out / (tag + ".pt")
    torch.save({n: p.detach().cpu() for n, p in net.state_dict().items()}, path)
    dev = bank(DEV)
    counts = Counter()
    wins = Counter()
    success_steps = 0
    for row in pool.map(dev_episode, [(r, path) for r in dev]):
        log(out, tag+".jsonl", row)
        counts[row["status"]] += 1
        wins[row["family"]] += row["success"]
        success_steps += row["success"] * row["steps"]
    score = dict(tag=tag, epoch=epoch, n=len(dev), success=counts["SUCCESS"], families=dict(wins),
                 success_steps=success_steps, statuses=dict(counts), weights_sha256=sha(path))
    log(out, "scores.jsonl", score)
    print("dev", tag, score, flush=True)
    rank = (score["success"], -success_steps, -epoch)
    if best is None or rank > best:
        shutil.copyfile(path, out / "frozen.pt")
        save(out / "selected.json", score)
        return rank
    return best


def supervised(out, rng, net, opt, pool):
    data = teacher_data(out)
    count = len(data["action"])
    sample = {key: a[:min(count, 128)] for key, a in data.items()}
    tech, _ = losses(net, sample)
    tech.backward()
    opt.zero_grad(set_to_none=True)
    save(out / "pilot.json", dict(device=torch.cuda.get_device_name(), loss=float(tech.detach()),
                                  rows=len(sample["action"]), **memory()))
    del tech
    best = None
    for epoch in range(1, 13):
        sums = np.zeros(3)
        order = rng.permutation(count)
        for start in range(0, count, 128):
            ids = order[start:start+128]
            batch = {key: value[ids] for key, value in data.items()}
            objective, components = losses(net, augment(batch, int(rng.integers(8))))
            opt.zero_grad(set_to_none=True)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            sums += np.array([v.item() for v in components]) * len(ids)
            memory()
        row = dict(epoch=epoch, rows=count, action_aux_service=(sums/count).tolist(),
                   last_grad_norm=float(norm), **memory())
        log(out, "training.jsonl", row)
        print("epoch", epoch, row, flush=True)
        if epoch in (4, 8, 12):
            best = evaluate(out, f"epoch-{epoch:02}", epoch, net, best, pool)


def rollout(rows, net, rng):
    envs = [environment(row) for row in rows]
    encoders = [Encoder() for _ in rows]
    records = [[] for _ in rows]
    traces = [[] for _ in rows]
    while True:
        active = [i for i, env in enumerate(envs) if env.status is Status.RUNNING]
        if not active:
            break
        batch = [encoders[i].encode(BlindView.observe(envs[i].view)) for i in active]
        with torch.no_grad():
            logits = net(*from_encodings(batch))[0] / .8
            probs = logits.softmax(-1).double().cpu().numpy()
        for i, inputs, p in zip(active, batch, probs):
            p /= p.sum()
            action = int(rng.choice(8, p=p))
            records[i].append((inputs, action))
            traces[i].append(str(action))
            envs[i].step(MOVES[action])
    results = []
    for row, env, trace in zip(rows, envs, traces):
        success = int(env.status is Status.SUCCESS)
        results.append(dict(name=row["name"], family=row["family"], success=success, status=env.status.name,
                            steps=env.steps, refuels=env.refuels, repairs=env.repairs, moves="".join(trace),
                            reward=success - .002 * min(env.steps, 100)))
    return results, records


def reinforce(out, rng, net, opt, pool):
    by_family = defaultdict(list)
    for row in bank(T00):
        by_family[row["family"]].append(row)
    if len(by_family) != 10:
        raise ValueError("Expected ten T00 families")
    best = None
    panel = None
    for step in range(1, 17):
        rows = [members[int(rng.integers(len(members)))] for _, members in sorted(by_family.items())]
        outcomes, experiences = rollout(rows, net, rng)
        if panel is None:
            # At most 120 observations from the first train batch before any RL update.
            samples = [v for experience in experiences for v, _ in experience[::max(1, len(experience)//12)][:12]]
            panel = from_encodings(samples)
            np.savez_compressed(out / "first-panel.npz", **{k: t.cpu().numpy() for k,t in zip(INPUTS,panel)})
        with torch.no_grad():
            before = net(*panel)[0].detach()
            old = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
        opt.zero_grad(set_to_none=True)
        for row, trajectory in zip(outcomes, experiences):
            log(out, "episodes.jsonl", dict(update=step, **row))
            for start in range(0, len(trajectory), 128):
                inputs, actions = zip(*trajectory[start:start+128])
                logits = net(*from_encodings(inputs))[0]/.8
                chosen = torch.as_tensor(actions, device="cuda")[:, None]
                logp_sum = logits.log_softmax(-1).gather(1, chosen).sum()
                (-(row["reward"]-.5)*logp_sum/len(rows)).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            after = net(*panel)[0]
            diff = (after-before).abs()
            prob_delta = ((after/.8).softmax(-1)-(before/.8).softmax(-1)).abs().amax(dim=-1)
            change = {n: float((p-old[n]).abs().max()) for n,p in net.named_parameters() if n in old}
            metric = dict(step=step, grad_norm=float(norm), parameter_max_delta=change,
                          changed_argmax=int((after.argmax(-1)!=before.argmax(-1)).sum()),
                          changed_distributions=int((prob_delta>1.e-7).sum()), max_probability_delta=float(prob_delta.max()),
                          max_logit_delta=float(diff.max()), panel=len(panel[0]), **memory())
        log(out, "updates.jsonl", metric)
        print("RL",step,"actions",metric["changed_argmax"],"peak",metric["reserved"],flush=True)
        if step == 1 and (not max(change.values()) or not metric["changed_distributions"]):
            raise RuntimeError("First update did not change parameters and physical move distribution")
        if step in (4, 8, 16):
            best = evaluate(out, f"update-{step:02}", step, net, best, pool)


def run(stage):
    seed = {"J01s": 20502, "J02": 20503}[stage]
    check_d4()
    checked(T00)
    checked(DEV)
    checked(BASE)
    if stage == "J02" and not (RUNS / "J01s/summary.json").is_file():
        raise ValueError("J01s incomplete")
    out = RUNS / stage
    out.mkdir(parents=True, exist_ok=False)
    begin = time.time()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        torch.cuda.set_per_process_memory_fraction(min(1., LIMIT/torch.cuda.get_device_properties(0).total_memory))
        torch.cuda.reset_peak_memory_stats()
        net = load_initial(BASE[0]) if stage == "J01s" else restore(RUNS / "J01s/frozen.pt")
        source = BASE[0] if stage == "J01s" else RUNS / "J01s/frozen.pt"
        initial = RUNS / "J00/initial.pt"
        if stage == "J01s" and initial.is_file():
            net = restore(initial)
            source = initial
        net.base.requires_grad_(False)
        torch.save(net.state_dict(), out / "initial.pt")
        base_hash = state_digest(net.base)
        if base_hash != state_digest(load_initial(BASE[0]).base):
            raise ValueError("Frozen I02 base differs")
        sources = [Path(__file__), HERE / "policy_impl.py", HERE / "route_base.py",
                   HERE / "protocol.md", ROOT / "results/E-0018/policy.py",
                   *(ROOT / "maze" / f for f in ("interface.py", "grid.py", "environment.py", "levels.py", "memory.py"))]
        save(out / "manifest.json", dict(stage=stage, seed=seed, start=begin, torch=str(torch.__version__),
             device=torch.cuda.get_device_name(), source=str(source), source_sha256=sha(source),
             initial_sha256=sha(out / "initial.pt"), base_state_sha256=base_hash, t00=T00[1], dev=DEV[1],
             sources={str(p.relative_to(ROOT)): sha(p) for p in sources}, d4="passed 64 basis checks"))
        net = net.cuda().eval()
        rate = .0007 if stage == "J01s" else .00015
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=rate,
                                weight_decay=.0001 if stage == "J01s" else .01)
        with ProcessPoolExecutor(max_workers=2, initializer=setup_eval) as pool:
            routine = supervised if stage == "J01s" else reinforce
            routine(out, rng, net, opt, pool)
        if base_hash != state_digest(net.base):
            raise RuntimeError("Frozen I02 base changed")
        save(out / "summary.json", dict(seconds=time.time()-begin, selected=json.loads((out/"selected.json").read_text()),
             base_after_sha256=state_digest(net.base), artifacts={p.name: sha(p) for p in out.iterdir()}, **memory()))
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["check-d4", "J01s", "J02"])
    args = parser.parse_args()
    if args.phase == "check-d4":
        check_d4()
        print("64 D4 basis checks passed")
    else:
        run(args.phase)
