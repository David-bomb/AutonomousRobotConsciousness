"""Freeze the named historical fuel-strict threshold around the new W9 tensors, then run independent control."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from backup import HERE as BASE, RL
from context import RUN
from stage import LOCAL, ROOT, sha, write

BRANCH=RUN/"fixed-strict"
SROOT=BRANCH/"model-root"
SRL=SROOT/"results/RL90-2steps"
CONFIG=[1,.60,3.5,.25]


def freeze():
    import torch
    BRANCH.mkdir(exist_ok=True)
    parent=json.loads((RUN/"parent-registration.json").read_bytes())
    head=RUN/"trained/first/first-head.pt"
    tensor_package=torch.load(head,map_location="cpu",weights_only=True)
    first=SRL/"transfer/first-choice"
    first.mkdir(exist_ok=False,parents=True)
    fixed=first/"frozen.pt"
    torch.save({**tensor_package,"config":CONFIG},fixed)
    new_package=torch.load(fixed,map_location="cpu",weights_only=True)
    if new_package["config"]!=CONFIG or not all(torch.equal(v,new_package["state"][k]) for k,v in tensor_package["state"].items()):
        raise ValueError(fixed)
    selected_first=LOCAL/"transfer/first-choice/seal.json"
    registration=json.loads(selected_first.read_bytes())
    registration["files"]["frozen.pt"]=sha(fixed)
    write(first/"seal.json",registration)
    source_spec=json.loads((LOCAL/"wave9/candidate-first.json").read_bytes())
    files={}
    for rel,expected in source_spec["files"].items():
        src=(LOCAL/"wave9"/rel).resolve()
        if sha(src)!=expected:
            raise ValueError(src)
        if rel==source_spec["weights"]:
            continue
        dest=SROOT/src.relative_to(ROOT)
        if dest not in (fixed,first/"seal.json"):
            dest.parent.mkdir(exist_ok=True,parents=True)
            os.link(src,dest)
        files[rel]=sha(dest)
    folder=SRL/"wave9"
    design=dict(primary_selection=False,family="first",config=CONFIG,first_head_sha256=sha(head),
                parent_sha256=parent["sha256"],diagnostic="historical fuel-strict inference on the full retrained parent",
                selection_effect="none; do not use official outcomes for W36 or W9 qualification")
    write(BRANCH/"registration.json",design)
    write(folder/"selection.json",{"family":"first","diagnostic_registration":sha(BRANCH/"registration.json")})
    files["selection.json"]=sha(folder/"selection.json")
    extras=dict(json.loads((LOCAL/"wave4/seal.json").read_bytes())["extra_train"])
    for n,r in json.loads((RL/"development-seven/manifest.json").read_bytes())["banks"].items():
        extras["../development-seven/"+n]=r["sha256"]
    for rel in extras:
        src=(LOCAL/"wave9"/rel).resolve()
        dest=(folder/rel).resolve()
        dest.parent.mkdir(exist_ok=True,parents=True)
        os.link(src,dest)
    write(folder/"seal.json",dict(entry="first_combined",weights="selection.json",pythonpath=["."],files=files,extra_train=extras))
    for rel,h in files.items():
        if sha((folder/rel).resolve())!=h:
            raise ValueError(rel)
    print("fixed strict frozen",sha(fixed),"seal",sha(folder/"seal.json"),flush=True)


def evaluate(workers):
    # Primary gate must be complete before a diagnostic accesses official control maps.
    if not (RUN/"new-selection/wave9-decision.json").is_file():
        raise ValueError("Finish and freeze the primary development selection first")
    parent=json.loads((RUN/"parent-registration.json").read_bytes())
    final=Path(parent["external_root"])/"results/RL90-2steps/wave4/seal.json"
    if sha(final)!=parent["sha256"]:
        raise ValueError(final)
    out=BRANCH/"new-control"
    out.mkdir(exist_ok=False)
    spec=SRL/"wave9/seal.json"
    env=dict(os.environ,DIPLOM_ROOT=str(SROOT),PYTHONPATH=str(BASE/"guard")+os.pathsep+os.environ.get("PYTHONPATH",""))
    subprocess.run([sys.executable,"-B",str(RL/"verify/evaluate.py"),"final","--seal",str(spec),
                    "--seal-sha256",sha(spec),"--output",str(out),"--workers",str(workers)],env=env,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","evaluate"))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if RUN.name!="retrained-parent":
        raise ValueError("Select W9_REPRO_BRANCH=retrained-parent")
    if args.action=="freeze":
        freeze()
    else:
        evaluate(args.workers)
