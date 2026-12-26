"""Independent, bounded stage checks for E-0114. No training module imports.

The reviewer supplies the first external anchor and the exact stage. An accepted
prefix is checked on every block. The only possible writes are the individual
approval gates, and only with --publish. --audit-pilot is strictly read-only.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

CHECKER = "80ea4317203df42f98c15d9fcc8d2963a1600d1f09970e4871efb7c8bdeab1d4"
ROOT = Path(__file__).absolute().parents[1]
SCRIPT = ROOT / "control/review_stage.py"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def checker():
    p = ROOT / "control/review_block.py"
    need(p.resolve() == p and p.stat().st_nlink == 1, "checker path")
    data = p.read_bytes()
    need(hashlib.sha256(data).hexdigest() == CHECKER, "checker SHA")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("block_check", p))
    exec(compile(data, str(p), "exec"), mod.__dict__)
    need(mod.ROOT == ROOT, "project root")
    return mod


def stage_bounds(b, args):
    pilot = args.lane == "pilot"
    need(pilot == args.audit_pilot, "pilot is read-only")
    need(args.arm in (("continuous", "restart") if pilot else ("a54", "new54", "old54")), "arm")
    ns = [i for i, t in enumerate(b.plan(pilot), 1) if t["stage"] == args.stage]
    need(args.index in ns and (not pilot or args.index == 1), "stage bounds")
    if args.index == 1:
        need(args.previous == "-" and args.parent == args.registration, "root anchor")
    else:
        need(b.is_sha(args.previous), "prior gate SHA")
    need(all(b.is_sha(a) for a in (args.code, args.registration, args.parent, args.first_meta)), "pins")
    return ns[-1]


def folder_for(b, work, arm):
    return b.path(work / "gates" / arm)


def existing(b, work, arm, n):
    return b.raw(folder_for(b, work, arm) / f"{n:04d}.json")


def check_prefix(b, work, args, index, parent, previous):
    folder = folder_for(b, work, args.arm)
    expected = {f"{i:04d}.json" for i in range(1, index)}
    seen = {p.name for p in folder.iterdir()} if folder.exists() else set()
    need(seen == expected, "missing, stray or duplicate verdict")
    last = None
    prior_meta = args.registration
    for i in range(1, index):
        gate = b.record(folder / f"{i:04d}.json")
        need(gate["index"] == i and gate["prior_gate"] == last and gate["parent"] == prior_meta
             and gate["verdict"] == "pass" and gate["reviewer_sha"] == CHECKER, "gate chain")
        last = b.digest(b.pack(gate))
        prior_meta = gate["meta"]
    need(last == previous and prior_meta == parent, "external prefix")


def sealed(b, run, index, parent, registration, timeout):
    deadline = time.monotonic() + timeout
    attempts = b.path(run / "attempts")
    while True:
        found = {}
        for folder in attempts.iterdir():
            commit = b.path(folder / "COMMIT")
            if not os.path.lexists(commit):
                continue
            seal = b.record(commit)
            i = seal["index"]
            need(b.integer(i, 1) and i not in found and i <= index and b.is_sha(seal["meta"]),
                 "competing or unexpected generation")
            found[i] = (folder, seal["meta"])
        need(set(range(1, index)) <= found.keys(), "committed prefix lost")
        if index in found:
            folder, key = found[index]
            entry = b.record(folder / "meta.json", key)
            need(entry["index"] == index and entry["parent"] == parent
                 and entry["registration"] == registration, "unexpected parent")
            return key
        need(time.monotonic() < deadline, "timed out waiting for COMMIT")
        time.sleep(1)


def audit_pilot(b, args, work, run):
    """Check both saved pilot gates with no disk mutations, including the first
    in the presence of the later sealed checkpoint."""
    import numpy as np
    import torch

    first, last = (b.record(folder_for(b, work, args.arm) / f"{i:04d}.json") for i in (1, 2))
    need(first["meta"] == args.first_meta and first["parent"] == args.registration, "first pilot meta")
    check_prefix(b, work, args, 3, last["meta"], b.digest(b.pack(last)))
    args.index, args.parent, args.meta = 2, args.first_meta, last["meta"]
    gate, dest = b.verify(args)
    need(b.raw(dest) == b.pack(gate), "last gate replay")
    entries, _ = b.receipt_chain(work, run, args)
    reg = b.record(run / "registration.json", args.registration)
    names = [row["name"] for row in b.record(work / "data/learn/rows.json", reg["learn"])]
    q = b.Draws(names, "adaptive", None)
    rng = b.random.Random(b.seed("pilot", "permute"))
    counts = dict.fromkeys(b.COUNTS, 0)
    prior = reg["initial"]
    for i, item in enumerate(entries, 1):
        cfg = reg["plan"][i-1]
        state = b.load_state(item)
        (wave,) = b.read_waves(item)
        q.wave(wave["groups"], cfg)
        q.verify(state["queue"])
        rows, updates = b.check_wave(wave, rng, "pilot", np)
        stats = b.summary(rows)
        b.same(item[2]["summary"], stats, "pilot summary")
        increments = dict(waves=1, groups=32, rides=len(rows), steps=stats["steps"], updates=updates)
        counts = {k: counts[k]+increments[k] for k in b.COUNTS}
        b.same(state["counts"], counts, "pilot counts")
        b.same(state["shuffle"], rng.getstate(), "pilot RNG")
        b.check_state(state, prior, cfg, wave["stats"]["nonzero"], torch)
        prior = item[1]["parts"]
        old = first if i == 1 else last
        b.same(old["model"], prior["model"], "pilot model")
        b.same(old["noise"], b.digest(b.pack([wave["noise"]])), "pilot noise")
        b.same(old["measured"], dict(wins=stats["success"], reward=stats["ret"], steps=stats["steps"],
                                    informative=wave["stats"]["informative"], nonzero=wave["stats"]["nonzero"]),
               "pilot metrics")
        print("CHECKED", args.arm, i, b.digest(b.pack(old)), flush=True)
    need(not torch.cuda.is_initialized(), "CUDA not allowed")


def live(b, args, work, run, end):
    script_sha = b.digest(b.raw(SCRIPT))
    previous = None if args.previous == "-" else args.previous
    for i in range(args.index, end + 1):
        args.index = i
        check_prefix(b, work, args, i, args.parent, previous)
        args.meta = sealed(b, run, i, args.parent, args.registration, 3300)
        if i == args.first:
            need(args.meta == args.first_meta, "external first meta")
        gate, dest = b.verify(args)
        need(gate["prior_gate"] == previous and gate["stage"] == args.stage
             and gate["parent"] == args.parent and gate["meta"] == args.meta
             and gate["reviewer_sha"] == CHECKER, "independent verdict")
        gate["stage_reviewer_sha"] = script_sha
        need(b.digest(b.raw(SCRIPT)) == script_sha, "changed stage checker")
        check_prefix(b, work, args, i, args.parent, previous)
        need(sealed(b, run, i, args.parent, args.registration, 0) == args.meta, "changed tip")
        data = b.pack(gate)
        b.publish(dest, data)
        need(existing(b, work, args.arm, i) == data, "gate readback")
        previous, args.parent = b.digest(data), args.meta
        print("ACCEPTED", b.pack(dict(index=i, arm=args.arm, counts=gate["counts"], meta=gate["meta"],
                                          measured=gate["measured"], model=gate["model"],
                                          gate=previous)).decode(), flush=True)
        if b.path(run / "PAUSE").exists():
            print("PAUSED", args.arm, i, previous, flush=True)
            return
    print("STAGE_ACCEPTED", args.lane, args.arm, args.stage, end, previous, flush=True)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "use -I -B")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", choices=("pilot", "alpha", "beta"))
    ap.add_argument("arm")
    ap.add_argument("stage", type=int)
    ap.add_argument("index", type=int)
    for name in ("code", "registration", "previous", "parent", "first_meta"):
        ap.add_argument(name)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-pilot", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    args.first = args.index
    b = checker()
    end = stage_bounds(b, args)
    work = b.path(ROOT / "exec" / args.lane)
    run = b.path(work / "runs" / args.arm)
    reg = b.record(run / "registration.json", args.registration)
    need(reg["checker"] == CHECKER and reg["arm"] == args.arm and reg["code"] == args.code, "identity")
    if args.audit_pilot:
        audit_pilot(b, args, work, run)
    elif args.publish:
        live(b, args, work, run, end)


if __name__ == "__main__":
    main()
