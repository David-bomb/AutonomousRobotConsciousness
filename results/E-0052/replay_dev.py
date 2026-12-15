"""Reproduce the selected dev log with fresh policy objects. Output must be a new directory."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from policy_impl import HERE, MOVES, ROOT, load_policy
from maze.environment import Environment, Status
from maze.levels import Level

sys.path.insert(0,str(ROOT/"results/E-0018"))
from policy import BlindView


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--long",action="store_true",help="Reproduce the separately registered DXL-R candidate")
    args=cli.parse_args()
    m=json.loads((HERE/("handoff-long.json" if args.long else "handoff-manifest.json")).read_text(encoding="utf-8-sig"))
    for path,sha in m["code_and_data"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f"Hash mismatch: {path}")
    expected=[json.loads(line) for line in (HERE/m["dev_reference"]).read_text().splitlines()]
    source=ROOT/"results/E-0018/data/dev.jsonl"
    cases=[json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines()]
    assert len(cases)==len(expected)==100
    args.out.mkdir(parents=True,exist_ok=False)
    mismatches=[]
    success=0
    torch.set_num_threads(1)
    with (args.out/"dev.jsonl").open("x",encoding="utf-8") as file:
        for case,want in zip(cases,expected,strict=True):
            level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
            env=Environment(level)
            policy=load_policy(HERE/m["weights"])
            moves=[]
            while env.status is Status.RUNNING:
                action=policy(BlindView.observe(env.view))
                moves.append(str(MOVES.index(action)))
                env.step(action)
            got=dict(name=case["name"],family=case["family"],status=env.status.name,
                     success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,
                     repairs=env.repairs,moves="".join(moves))
            if any(want[k]!=v for k,v in got.items()):mismatches.append(case["name"])
            file.write(json.dumps(got)+"\n")
            success+=got["success"]
    result=dict(n=100,success=success,mismatches=mismatches,exact=not mismatches)
    (args.out/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)
    raise SystemExit(int(bool(mismatches)))
