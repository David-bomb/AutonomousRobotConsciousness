"""Verify the fresh W4, recollect physical training examples, refit the first head and pick its config."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys

from backup import DIP, RL
from context import RUN, branch
from stage import sha, write

TRAIN = RUN/"trained/first"


def parent():
    p = json.loads((RUN/"parent-registration.json").read_bytes())
    s = Path(p["seal"])
    if sha(s)!=p["sha256"]:
        raise ValueError(s)
    return p,s


def register(spec, expected):
    if sha(spec)!=expected:
        raise ValueError("New W4 seal differs from director's registration")
    root = spec.resolve().parents[3]
    if spec.resolve().parent!=root/"results/RL90-2steps/wave4" or spec.name not in ("seal.json","inference-before-qualification.json"):
        raise ValueError("Expected canonical directory structure under the new root")
    reg=json.loads(spec.read_bytes())
    for name,h in reg["files"].items():
        f=(spec.parent/name).resolve()
        if not f.is_relative_to(root) or sha(f)!=h:
            raise ValueError(f)
    RUN.mkdir(exist_ok=True)
    local_root=RUN/"parent-root"
    local_spec=local_root/"results/RL90-2steps/wave4/seal.json"
    for name,h in reg["files"].items():
        src=(spec.parent/name).resolve()
        target=local_root/src.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file():
            os.link(src,target)
        if sha(target)!=h:
            raise ValueError(target)
    local_spec.parent.mkdir(exist_ok=True,parents=True)
    with local_spec.open("xb") as out:
        out.write(spec.read_bytes())
    write(RUN/"parent-registration.json",dict(root=str(local_root),seal=str(local_spec),
            external_registration=str(spec.resolve()),external_root=str(root),
            sha256=expected,files=len(reg["files"]),original_sha256=sha(RL/"wave4/seal.json")))
    TRAIN.mkdir(exist_ok=False,parents=True)
    source=RL/"transfer/first-choice"
    for name in ("first_policy.py","trials.py"):
        shutil.copyfile(source/name,TRAIN/name)
    code=(source/"train_select.py").read_bytes()
    old=sha(RL/"wave4/seal.json").encode()
    if code.count(old)!=1:
        raise ValueError("The original trainer's parent binding changed")
    (TRAIN/"train_select.py").write_bytes(code.replace(old,expected.encode()))
    write(RUN/"trainer-binding.json",dict(original_sha256=sha(source/"train_select.py"),
            new_sha256=sha(TRAIN/"train_select.py"),old_parent=old.decode(),new_parent=expected,
            change="Only the parent's expected SHA-256 literal was replaced. Optimizer, loss, parameters, seed, and pick rule are unchanged."))


def modules():
    from guard import sitecustomize  # The physical collector may read maps, but no past selection answers.
    reg,spec=parent()
    root=Path(reg["root"])
    os.environ["DIPLOM_ROOT"]=str(root)
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    sys.path[:0]=[str(TRAIN),str(root),str(DIP)]
    import maze
    # Dataset geometry() is used exclusively for validating raw training maps.
    if str(DIP/"maze") not in maze.__path__:
        maze.__path__.append(str(DIP/"maze"))
    import first_policy as policy
    import trials
    import train_select
    if policy.DIP!=root or trials.pol.DIP!=root:
        raise ValueError("Trainer loaded the wrong W4")
    fuel_module=Path(sys.modules["fuel_policy"].__file__).resolve()
    if fuel_module!=root/"results/RL90-2steps/fuelreturn/fuel_policy.py":
        raise ValueError(f"Wrong fuel policy loaded from {fuel_module}")
    spatial=(fuel_module.parent.parent/"survey/spatial.pt").resolve()
    parent_files=json.loads(spec.read_bytes())["files"]
    if sha(spatial)!=parent_files["../survey/spatial.pt"]:
        raise ValueError(f"Training did not load the registered spatial parent: {spatial}")
    trials.ROOT=DIP/"results/E-0016"
    return trials,train_select


def prep_worker(phase):
    global trials,training,network
    trials,training=modules()
    network=training.load_head()[0] if phase=="pick" else None
    immutable_save=trials.save
    def save_result(path, data):
        # The coordinator already wrote the complete original bank manifest.
        if path.name not in ("pick-bank.json","fit-used-bank.json"):
            immutable_save(path,data)
    trials.save=save_result


def per_map(job):
    phase, row = job
    trials.bank=lambda _: [row]
    trials.experiment(phase,training.CONFIGS if phase=="pick" else None,network)
    return row["geometry"]


def collect(phase,workers):
    trials,training=modules()
    rows=trials.bank(phase)
    if len(rows)!=(192 if phase=="fit" else 100):
        raise ValueError(phase)
    f=TRAIN/("fit-used-bank.json" if phase=="fit" else "pick-bank.json")
    trials.save(f,dict(ranges=trials.RANGES[phase],maps=[dict(name=r["name"],geometry=r["geometry"],
                fuel=r["fuel"],health=r["health"],tier=r["tier"]) for r in rows]))
    with ProcessPoolExecutor(workers,initializer=prep_worker,initargs=(phase,)) as p:
        for i,key in enumerate(p.map(per_map,[(phase,r) for r in rows]),1):
            if key!=rows[i-1]["geometry"]:
                raise ValueError(key)
            if i%25==0:
                print("full-parent",phase,i,len(rows),flush=True)
    if phase=="fit":
        training.fit()
    else:
        training.pick()


if __name__=="__main__":
    if branch!="retrained-parent":
        raise ValueError("Select W9_REPRO_BRANCH=retrained-parent")
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest="action",required=True)
    reg=s.add_parser("register")
    reg.add_argument("seal",type=Path)
    reg.add_argument("sha256")
    for phase in ("fit","pick"):
        s.add_parser(phase).add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.action=="register":
        register(args.seal,args.sha256)
    else:
        collect(args.action,args.workers)
