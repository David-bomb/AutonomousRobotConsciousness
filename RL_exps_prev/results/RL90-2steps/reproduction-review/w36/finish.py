"""Continue the W36 measurement in stage order, using a literal Python executable."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prepare import OUT
from w36_runtime import BRANCH, BRANCH_OUT


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--from-stage",choices=["join","fit","pick","freeze","trials","promote","seal","origins","selection-check","official","control-check"],
                   default="pick")
    args=p.parse_args()
    stages={"join":["rebuild_samples.py","join"],"fit":["train.py"],
            "pick":["selection.py","pick","--workers",str(args.workers)],"freeze":["selection.py","freeze"],
            "trials":["selection.py","trials","--workers",str(args.workers)],"promote":["selection.py","promote"],
            "seal":["w36_runtime.py","seal"],"origins":["runtime_origins.py"],"selection-check":["compare.py","selection"],
            "official":["official.py","--workers",str(args.workers)],"control-check":["compare.py","control"]}
    for i,(name,(script,*arguments)) in enumerate(stages.items()):
        if i<list(stages).index(args.from_stage):continue
        if name in ("join","fit") and BRANCH!="rebuilt-parent":raise ValueError("New sample stages require rebuilt-parent")
        print(name, flush=True)
        subprocess.run([sys.executable,"-X","utf8","-B",str(OUT / script),*arguments],check=True)
    if BRANCH=="rebuilt-parent" and not json.loads((BRANCH_OUT/"previous-config-lock.json").read_bytes())["same"]:
        subprocess.run([sys.executable,"-B",str(OUT/"official.py"),"--workers",str(args.workers),"--original-config"],check=True)
        subprocess.run([sys.executable,"-B",str(OUT/"compare.py"),"control","--original-config"],check=True)


if __name__=="__main__":
    main()
