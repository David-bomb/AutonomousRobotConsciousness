"""Independent E18-dev driver shared by the registered E68, E69 and E77 reviews."""
import argparse
from collections import Counter
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
DEV = ROOT / "results/E-0018/data/dev.jsonl"
DEV_HASH = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
VERIFY = {68: "V68-REPEAT-1", 69: "V69-REPEAT-1", 77: "V77-REPEAT-1"}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def obj(path):
    return json.loads(path.read_bytes())


def put(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def bind(study, number):
    run = study / "runs"
    initial = []
    pins = {}
    if number == 69:
        selection = run / "ST69-DEV/selection.json"
        scores = []
        for u in (8,16,24):
            for arm in ("integral","single"):
                r = rows(selection.parent / f"{arm}-{u:02}.jsonl")
                assert len(r) == len({x["name"] for x in r}) == 100
                score = sum(rec["status"] == "SUCCESS" for rec in r)
                length = sum(rec["steps"] for rec in r if rec["status"] == "SUCCESS")
                scores.append((-score, length, u, arm != "integral", arm))
        neg, length, u, _, arm = min(scores)
        tag = f"{arm}-{u:02}"
        weights = run / "ST69-T" / (tag + ".pt")
        trace = selection.parent / (tag + ".jsonl")
        choice = obj(selection)["chosen"]
        assert (choice["arm"], choice["batch"], choice["score"], choice["successful_steps"], choice["weight_sha256"]) == (
            arm, u, -neg, length, sha(weights))
        initial = [study / n for n in ("policy_impl.py","guard_base.py","direction_base.py","route_base.py")]
        author_code = obj(selection.parent/"start.json")["source"]
        pins = {p:author_code[p.name] for p in initial}
    elif number == 68:
        selection = study / "handoff-manifest.json"
        info = obj(selection)
        weights, trace = study / info["weights"], study / info["dev_reference"]
        assert weights == run/"H-RT/frozen.pt" and trace == run/"H-F/ppo.jsonl"
        tag = "final-order-ppo"
        pins = {ROOT / k: v for k,v in info["code_and_data"].items()}
    else:
        selection = study / "freeze.json"
        info = obj(selection)
        weights, trace = Path(info["weights"]), Path(info["episodes"])
        assert weights == run/"LS03T/model.pt" and trace == run/"LS04S/episodes.jsonl"
        tag = "LS04S"
        lock = study / "source-lock.json"
        assert sha(lock) == info["source_lock"] and sha(weights) == info["weights_sha256"] and sha(trace) == info["episodes_sha256"]
        pins = {Path(k):v for k,v in obj(lock).items()}
        initial.append(lock)
    for path in pins:
        if path != DEV and path.suffix not in (".py", ".pt", ".md") and path != trace:
            raise ValueError(f"Unexpected replay dependency {path.name}")
    if any(sha(p) != h for p,h in pins.items()):
        raise ValueError("Author's code/data freeze differs from disk")
    files = [Path(__file__), selection, weights, trace, DEV, ROOT/"results/E-0018/policy.py", *initial, *pins]
    files += [ROOT/"maze"/(n+".py") for n in ("interface","environment","levels","grid","memory")]
    assert sha(DEV) == DEV_HASH
    return dict(tag=tag, weights=weights.relative_to(ROOT).as_posix(), trace=trace.relative_to(ROOT).as_posix(),
                dev=DEV_HASH, weights_sha=sha(weights), reference_sha=sha(trace),
                mode="fresh load_policy and Environment per E18-dev map; CPU, one thread, argmax; weights frozen",
                hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def run(study, number, out):
    freeze = obj(out/"freeze.json")
    assert freeze == bind(study, number)
    sys.path[:0] = [str(study),str(ROOT/"results/E-0018"),str(ROOT)]
    import torch
    import numpy as np
    import scipy
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy_impl import load_policy, BlindView
    assert {f.name for f in fields(BlindView)} == {"position","dx","dy","memory","window","last_move","moved","fuel_distance","repair_distance"}
    panel = rows(DEV)
    assert len(panel) == len({r["name"] for r in panel}) == 100
    codes = {a:str(i) for i,a in enumerate(Move)}
    torch.set_num_threads(1)
    dest = out / "episodes.jsonl"
    with torch.inference_mode(), dest.open("x", encoding="utf-8") as f:
        for r in panel:
            e = Environment(Level.parse("\n".join([r["name"], f'{r["fuel"]} {r["health"]}', *r["grid"]])))
            actor = load_policy(ROOT/freeze["weights"])
            moves = []
            while e.status is Status.RUNNING:
                action = actor(BlindView.observe(e.view))
                moves.append(codes[action])
                e.step(action)
            item = dict(name=r["name"],family=r["family"],status=e.status.name,success=int(e.status is Status.SUCCESS),
                        moves="".join(moves),steps=e.steps,refuels=e.refuels,repairs=e.repairs)
            f.write(json.dumps(item, ensure_ascii=False)+"\n")
            f.flush()
    tapes = rows(dest)
    ref_rows = rows(ROOT/freeze["trace"])
    refs = {r["name"]:r for r in ref_rows}
    complete = len(ref_rows)==len(refs)==100 and set(refs)=={r["name"] for r in tapes}
    diffs = [(r["name"], k, v, refs.get(r["name"],{}).get(k)) for r in tapes for k,v in r.items()
             if v != refs.get(r["name"],{}).get(k)]
    families = Counter()
    for r in tapes:
        families[r["family"]] += r["success"]
    result = dict(exact=complete and not diffs, full_panel=complete, unchanged=freeze==bind(study,number),
                  differences=diffs, finishes=sum(families.values()), families=families, commands=sum(r["steps"] for r in tapes),
                  stops=Counter(r["status"] for r in tapes), observations_sha=sha(dest), python=sys.version,
                  torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__)
    put(out/"verification.json",result)
    print(json.dumps({k:v for k,v in result.items() if k != "differences"}))
    return not (result["exact"] and result["unchanged"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("number", choices=list(VERIFY), type=int)
    cli.add_argument("stage", choices=("freeze","run"))
    args = cli.parse_args()
    study = ROOT / f"results/E-{args.number:04}"
    out = study / "verifier" / VERIFY[args.number]
    if args.stage == "freeze":
        frozen = bind(study, args.number)
        out.mkdir(exist_ok=True)
        put(out/"freeze.json",frozen)
        print(json.dumps({k:v for k,v in frozen.items() if k != "hashes"}))
    else:
        sys.exit(run(study,args.number,out))
