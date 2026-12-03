"""Independent evaluator's command. Compares every public CPU move with selected dev log."""
import argparse
import json
from pathlib import Path

import torch

from pilot import BlindView, Environment, HERE, MOVES, RUNS, Status, append, bank, digest, save
from policy_impl import load_policy


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="New directory for an independently registered run")
    args = parser.parse_args()
    manifest = json.loads((HERE/"handoff-manifest.json").read_text(encoding="utf-8-sig"))
    for path,sha in manifest["artifacts"].items():
        if digest(HERE/path)!=sha:
            raise RuntimeError(f"Hash mismatch: {path}")
    expected = [json.loads(line) for line in (HERE/manifest["reference"]).read_text().splitlines()]
    cases = bank("dev")
    assert len(cases)==len(expected)==100
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    mismatches = []
    for (family,level),want in zip(cases,expected,strict=True):
        if level.title!=want["name"]:
            raise RuntimeError("Reference row order mismatch")
        env, actor = Environment(level), load_policy(HERE/manifest["weights"])
        commands = []
        while env.status is Status.RUNNING:
            move = actor(BlindView.observe(env.view))
            commands.append(str(MOVES.index(move)))
            env.step(move)
        got = dict(name=level.title,family=family,moves="".join(commands),status=env.status.name,
                   success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs)
        if any(want[key]!=value for key,value in got.items()):
            mismatches.append(level.title)
        append(args.out/"dev.jsonl",got)
    report = dict(n=100,mismatches=mismatches,exact=not mismatches)
    save(args.out/"comparison.json",report)
    print(report)
    raise SystemExit(int(bool(mismatches)))
