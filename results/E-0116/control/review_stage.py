"""Independent, bounded stage checks for E-0116. No training module imports.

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

CHECKER = "2a3c31ffe79b97f08cfb8afe5a83073a30128b1ed00ab9a5d71242999a343336"
ROOT = Path(__file__).absolute().parents[1]
SCRIPT = ROOT / "control/review_stage.py"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def checker():
    p = ROOT / "control/review_block.py"
    need(p.resolve() == p and p.stat().st_nlink == 1 and
         all(not x.is_symlink() and not x.is_junction() for x in (p,*p.parents)), "checker path")
    data = p.read_bytes()
    need(hashlib.sha256(data).hexdigest() == CHECKER, "checker SHA")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("block_check", p))
    exec(compile(data, str(p), "exec"), mod.__dict__)
    need(mod.ROOT == ROOT, "project root")
    return mod


def stage_bounds(b, args):
    pilot = args.lane == "pilot"
    need(pilot == args.audit_pilot, "pilot is read-only")
    need(args.arm in (b.PILOTS if pilot else b.COURSES), "arm")
    need(args.code == b.PIN, "frozen course pin")
    ns = [i for i, t in enumerate(b.plan(pilot,args.arm), 1) if t["stage"] == args.stage]
    need(args.index in ns and (not pilot or args.stage == args.index == 1), "stage bounds")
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
        need(gate["code"]==args.code and gate["arm"]==args.arm and gate["registration"]==args.registration
             and gate["lane"]==args.lane and gate["learn"]==b.L and gate["index"] == i
             and gate["stage"]==b.plan(args.lane=="pilot",args.arm)[i-1]["stage"]
             and gate["prior_gate"] == last and gate["parent"] == prior_meta
             and gate["verdict"] == "pass" and gate["reviewer_sha"] == CHECKER, "gate chain")
        if args.lane!="pilot":
            need(gate["stage_reviewer_sha"]==b.digest(b.raw(SCRIPT)), "stage checker history")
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
    """Read-only post, after the two one-block pilot gates exist."""
    stamps = [b.record(folder_for(b,work,args.arm)/f"{n:04d}.json") for n in (1,2)]
    need(stamps[0]["meta"]==args.first_meta, "external first pilot meta")
    check_prefix(b,work,args,3,stamps[1]["meta"],b.digest(b.pack(stamps[1])))
    for i,stamp in enumerate(stamps,1):
        args.index,args.meta = i,stamp["meta"]
        gate,dest = b.verify(args,full=2)
        need(gate["stage"]==i and b.raw(dest)==b.pack(gate), "pilot replay")
        args.parent = args.meta
        print("CHECKED",args.arm,i,b.digest(b.pack(gate)),flush=True)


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
        b.deployment(work,args.code)
        need(b.digest(b.raw(ROOT/"control/review_block.py"))==CHECKER, "checker changed before release")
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


def synthetic(b):
    def inp(lane,name,stage,index):
        return argparse.Namespace(code=b.PIN,lane=lane,arm=name,stage=stage,index=index,
                                  audit_pilot=lane=="pilot",parent="3"*64,
                                  previous="-" if index==1 else "2"*64,
                                  registration="3"*64,first_meta="4"*64)
    rejected = 0
    def reject(item):
        nonlocal rejected
        try:
            stage_bounds(b,item)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("invalid scope accepted")
    n = 0
    for lane in ["alpha","beta"]:
        for arm,length in b.COURSES.items():
            first = 1
            for k,top in enumerate([6,14,22,30,38,46,54],1):
                if top > length:
                    reject(inp(lane,arm,k,first))
                    break
                for current in range(first,top+1):
                    need(stage_bounds(b,inp(lane,arm,k,current))==top,"stage boundary")
                    n += 1
                reject(inp(lane,arm,k,top+1))
                first = top+1
    for arm in b.PILOTS:
        pilot = inp("pilot",arm,1,1)
        need(stage_bounds(b,pilot)==1,"pilot audit entry")
        pilot.audit_pilot=False
        reject(pilot)
        reject(inp("pilot",arm,2,2))
    reject(inp("alpha","continuous",1,1))
    reject(inp("pilot","a54",1,1))
    for k,v in [("code","a"*64),("registration","6"*64),("first_meta","bad"),("previous","f"*64)]:
        a = inp("alpha","a54",1,1)
        setattr(a,k,v)
        reject(a)
    a = inp("alpha","a54",2,7)
    a.previous = "-"
    reject(a)
    need(n==288,"two course lengths")
    print("SYNTHETIC PASS",n,"boundaries",rejected,"rejected",flush=True)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "use -I -B")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    if sys.argv[1:]==["--synthetic"]:
        synthetic(checker())
        return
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
