"""Validate every completed official tape with the independent scalar physics and check immutable summaries."""
import argparse
import json
import subprocess
import sys
from context import RUN
from backup import RL
from stage import sha,write


def check(folder):
    control=folder/"new-control"
    seal=folder/"model-root/results/RL90-2steps/wave9/seal.json"
    before={n:sha(control/n) for n in ("summary.json","episodes.json","conditions.json")}
    subprocess.run([sys.executable,"-B",str(RL/"verify/evaluate.py"),"replay","--seal",str(seal),
                    "--seal-sha256",sha(seal),"--output",str(control)],check=True)
    if any(sha(control/n)!=h for n,h in before.items()):
        raise ValueError(control)
    summary=json.loads((control/"summary.json").read_bytes())
    write(folder/"independent-replay.json",dict(seal_sha256=sha(seal),files=before,
            episodes=sum(r["total"] for r in summary["banks"].values()),
            steps=sum(r["steps"] for r in summary["banks"].values()),scalar_check="all transitions"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fixed-strict",action="store_true")
    check(RUN/"fixed-strict" if p.parse_args().fixed_strict else RUN)
