"""Run the published official evaluator against the newly selected seal in an empty directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from backup import HERE as BASE, RL
from context import RUN as HERE
from stage import LOCAL, ROOT, sha, write


def run(workers,named_first=False):
    registration=HERE/"parent-registration.json"
    if registration.is_file():
        p=json.loads(registration.read_bytes())
        final=Path(p["external_root"])/"results/RL90-2steps/wave4/seal.json"
        provisional=Path(p["seal"])
        if sha(provisional)!=p["sha256"] or json.loads(final.read_bytes())!=json.loads(provisional.read_bytes()):
            raise ValueError("Qualified W4 differs from the parent used to collect or train W9")
        proof=dict(registered=p["sha256"],final=sha(final),canonical_path=str(final),equal_manifest=True)
        output_proof=HERE/"final-parent-check.json"
        if output_proof.is_file():
            if json.loads(output_proof.read_bytes())!=proof:
                raise ValueError(output_proof)
        else:
            write(output_proof,proof)
    spec = LOCAL/"wave9"/("named-first-seal.json" if named_first else "seal.json")
    output = HERE/("new-control-first" if named_first else "new-control")
    output.mkdir(exist_ok=False)
    cmd = [sys.executable, "-B", str(RL/"verify/evaluate.py"), "final", "--seal", str(spec),
           "--seal-sha256", sha(spec), "--output", str(output), "--workers", str(workers)]
    env = dict(os.environ, DIPLOM_ROOT=str(ROOT), PYTHONPATH=str(BASE/"guard")+os.pathsep+os.environ.get("PYTHONPATH",""))
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--named-first", action="store_true")
    args=p.parse_args()
    run(args.workers,args.named_first)
