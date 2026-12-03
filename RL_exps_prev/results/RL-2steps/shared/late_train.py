"""Reproduce the s900, Safety-400 and terminal Joint-400 stages on period-two rollouts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import torch

from .late_data import ALT, CACHE, DATA, EXP, HERE, env2

SUPERVISED = import_module("results.E-0016.sequence.alt_train")
SAFETY = import_module("results.E-0016.sequence.belief.safety")
JOINT = import_module("results.E-0016.sequence.belief.joint_train")
SUBSET = import_module("results.E-0016.sequence.belief.population").subset


def data(files, keys):
    pieces = {k: [] for k in keys}
    for name in files:
        with np.load(CACHE / name) as part:
            for key in keys:
                pieces[key].append(part[key])
    return {k: torch.from_numpy(np.concatenate(values)) for k, values in pieces.items()}


def export(pack, name):
    file = HERE / name
    scratch = file.with_suffix(".pending")
    torch.save(pack, scratch)
    scratch.replace(file)
    return DATA.digest(file)


def fit_exit():
    torch.set_num_threads(1)
    torch.manual_seed(1614)
    rng = np.random.default_rng(1614)
    source = HERE.parent / "conservative/mission.pt"
    net = ALT.ExitNet().cuda()
    missing, extra = net.load_state_dict(torch.load(source, weights_only=True), strict=False)
    assert missing and not extra and all(k.startswith("exit_") for k in missing)
    assert np.array_equal(net.wall_prior.detach().cpu().numpy(), np.load(CACHE / "prior.npy"))
    keys = ("x", "exits", "legal", "gradient", "slack", "best", "viable")
    regular_files = sorted(CACHE.glob("regular-*.npz"))
    clean_files = sorted(CACHE.glob("clean-*.npz"))
    assert len(regular_files) == 60 and len(clean_files) == 40
    regular = data(regular_files, keys)
    clean = data(clean_files, (*keys, "partial", "weight", "target"))
    for name, weight in net.named_parameters():
        weight.requires_grad_(name.startswith("exit_"))
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.0006)
    weights = clean.pop("weight").numpy().astype(np.float64)
    targets = clean.pop("target").numpy()
    result = SUPERVISED.supervised(net, regular, clean, weights/weights.sum(), targets, opt, rng, 900)
    sig = export(net.cpu().state_dict(), "exit.pt")
    DATA.save(HERE / "exit-fit.json", dict(result=result, source=DATA.digest(source), sha256=sig,
              regular=len(regular["x"]), clean=len(clean["x"]), successful_clean_states=int((weights>0).sum())))
    print("exit", result, sig, flush=True)


def safety_data(files):
    fields = ("x", "exits", "walk", "legal", "viable", "gradient", "slack", "default")
    d = data(files, fields)
    for old, new in (("exits","exit"), ("legal","ok"), ("gradient","sign")):
        d[new] = d.pop(old)
    return d


def fit_safety():
    files = sorted(CACHE.glob("safety-*.npz"))
    assert len(files) == 40
    DATA.save(HERE / "collect-400.json", dict(parts={p.name: DATA.digest(p) for p in files}))
    # The archived trainer owns the 320/80 split, loss, optimizer and checkpoint rule.
    # Redirect its dataset provider and its output directory in this process only.
    SAFETY.dataset = safety_data
    SAFETY.HERE = HERE
    SAFETY.main()


def package():
    n = DATA.read(HERE / "safety.json")["selected"]
    return dict(base=torch.load(HERE / "exit.pt", weights_only=True),
                safety=torch.load(HERE / f"safety-{n}.pt", weights_only=True),
                tables=torch.from_numpy(np.load(CACHE / "tables.npy")))


def joint_init():
    torch.set_num_threads(1)
    JOINT.Environment = env2
    JOINT.net = JOINT.Joint(package())


def trial(job):
    row, weights, phase = job
    path = CACHE / (phase+"-"+row["name"]+".json")
    if path.exists():
        record = DATA.read(path)
        assert record["weights"] == weights
        return record["result"]
    result = JOINT.trial((row, weights))
    DATA.save(path, dict(weights=weights, result=result))
    return result


def sweep(pool, bank, weights, phase):
    runs = []
    for r in pool.map(trial, [(r,weights,phase) for r in bank]):
        runs.append(r)
        if len(runs) % 12 == 0:
            print(phase, len(runs), "/", len(bank), flush=True)
    stats = []
    for j, w in enumerate(weights):
        wins = Counter(r["tier"] for r in runs if r["runs"][j]["outcome"] == "SUCCESS")
        stats.append(dict(weights=w, wins=sum(wins.values()), minimum=min(wins[t] for t in ("H1","H2","H3","H4"))))
    DATA.save(HERE / (phase+".json"), dict(scores=stats,records=runs))
    return stats


def fit_joint(workers):
    bank = DATA.rows(EXP / "sequence/train.jsonl")
    # Read the original candidate grid, independent of the historical scores.
    grid = DATA.read(EXP / "sequence/runs/joint400/config.json")["search"]
    with ProcessPoolExecutor(workers, initializer=joint_init) as pool:
        screen = sweep(pool, SUBSET(bank[500:600], 9), grid, "joint-fit")
        ranked = sorted(screen, key=lambda r: (-r["wins"], -r["minimum"]))
        finalists = [r["weights"] for r in ranked[:5]]
        for w in grid[:2]:
            if w not in finalists:
                finalists.append(w)
        held = sweep(pool, SUBSET(bank[1300:1400], 18), finalists, "joint-selection")
    best = max(held, key=lambda r: (r["wins"], r["minimum"]))
    pack = package()
    pack["linear"] = torch.tensor(best["weights"], dtype=torch.float64)
    sig = export(pack, "late.pt")
    DATA.save(HERE / "late-frozen.json", dict(sha256=sig, selected=best, period=2, screen_maps=36,
              selection_maps=72, states=DATA.read(HERE / "safety.json")["training_states"],
              mission=DATA.digest(HERE.parent/"conservative/mission.pt"), exit=DATA.digest(HERE/"exit.pt")))
    print("late frozen", sig, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["exit", "safety", "joint"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "exit":
        fit_exit()
    elif args.phase == "safety":
        fit_safety()
    else:
        fit_joint(args.workers)
