"""Measure all four historical banks from fresh starts with the published evaluator."""
import argparse
import subprocess
import sys
from prepare import RUN, sha
from w36_runtime import BRANCH_OUT, RELEASE, RL, workers as stage_workers


def run(workers,original_config):
    spec=(RL/"wave36-original-config" if original_config else RELEASE)/"seal.json"
    output=(BRANCH_OUT/"original-config" if original_config else BRANCH_OUT)/"control"
    output.mkdir(exist_ok=False)
    subprocess.run([sys.executable,"-B",str(RUN/"verify/evaluate.py"),"final","--seal",str(spec),
                    "--seal-sha256",sha(spec),"--output",str(output),"--workers",str(stage_workers(workers))],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--original-config",action="store_true")
    args=p.parse_args()
    run(args.workers,args.original_config)
