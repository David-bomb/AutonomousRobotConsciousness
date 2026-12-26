"""Materialize only registered inference code/inputs and substitute both newly trained components."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from backup import DIP, RL, HERE as BASE
from context import RUN as HERE

ROOT = HERE/"model-root"
LOCAL = ROOT/"results/RL90-2steps"
TRAIN = HERE/"trained"


def sha(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(data,indent=2,sort_keys=True)+"\n")


def run():
    ROOT.mkdir(exist_ok=True)
    if any(p.is_file() for p in ROOT.rglob("*")):
        raise ValueError("Inference staging directory already contains files")
    reg = json.loads((RL/"wave9-candidates.json").read_bytes())
    rebuilt = {"results/RL90-2steps/transfer/first-choice/frozen.pt": TRAIN/"first/frozen.pt",
               "results/RL90-2steps/transfer/topology/primary/maps.bin": BASE/"trained/joint/maps.bin",
               "results/RL90-2steps/transfer/first-choice/seal.json": TRAIN/"first/seal.json"}
    expected_files=dict(reg["dependency_hashes"])
    parent_sources={}
    parent_ref=HERE/"parent-registration.json"
    if parent_ref.is_file():
        parent=json.loads(parent_ref.read_bytes())
        spec=Path(parent["seal"])
        source_root=Path(parent["root"])
        if sha(spec)!=parent["sha256"]:
            raise ValueError(spec)
        fresh_parent=json.loads(spec.read_bytes())["files"]
        for rel,h in {**fresh_parent,"seal.json":parent["sha256"]}.items():
            source=(spec.parent/rel).resolve()
            name=source.relative_to(source_root).as_posix()
            if sha(source)!=h:
                raise ValueError(source)
            expected_files[name]=h
            parent_sources[name]=source
        old_w4=json.loads((RL/"wave4/seal.json").read_bytes())["files"]
        for rel in old_w4:
            name=(RL/"wave4"/rel).resolve().relative_to(DIP).as_posix()
            if name not in parent_sources:
                raise ValueError(f"New W4 lacks previously used dependency: {name}")
        top_rel="results/RL90-2steps/transfer/topology/primary/seal.json"
        original_top=json.loads((DIP/top_rel).read_bytes())
        original_top.update(control="wave4 seal "+parent["sha256"],source_seal=reg["dependency_hashes"][top_rel])
        write(HERE/"joint-registration.json",original_top)
        rebuilt[top_rel]=HERE/"joint-registration.json"
    hashes = {}
    for name, expected in expected_files.items():
        source = rebuilt.get(name,parent_sources.get(name,DIP/name))
        target = ROOT/name
        origin = sha(source)
        if name not in rebuilt and origin!=expected:
            raise ValueError(source)
        target.parent.mkdir(exist_ok=True,parents=True)
        if name in rebuilt and not parent_ref.is_file():
            shutil.copyfile(source,target)
        else:
            # Create local paths to immutable dependencies without duplicating a 235 MB bank.
            os.link(source,target)
        hashes[os.path.relpath(target,LOCAL/"wave9").replace("\\","/")] = origin
    folder = LOCAL/"wave9"
    folder.mkdir()
    code = RL/"first_combined.py"
    if sha(code)!=reg["code"]:
        raise ValueError(code)
    shutil.copyfile(code,folder/code.name)
    hashes[code.name]=reg["code"]
    for family in ("first","combined"):
        name = f"weights-{family}.json"
        write(folder/name,dict(family=family))
        write(folder/f"candidate-{family}.json",dict(entry="first_combined",weights=name,pythonpath=["."],
               files={**hashes,name:sha(folder/name)}))
    # Inputs for normal verify/evaluate.py bank audit. They contain maps and initial stocks only.
    for rel in ("results/E-0016/sequence/spatial/large.jsonl","results/E-0016/sequence/train.jsonl",
                *(f"results/RL90-2steps/development-seven/block-{i}.jsonl" for i in range(1,5))):
        dest = ROOT/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        os.link(DIP/rel,dest)
    write(HERE/"stage-hashes.json",{"rebuilt": {k:sha(v) for k,v in rebuilt.items()},
            "dependency_hashes":hashes,"entry":reg["code"]})
    if parent_ref.is_file():
        original_plan=json.loads((RL/"wave9-plan.json").read_bytes())
        plan=dict(source_plan=reg["plan"],candidates=original_plan["candidates"],qualification=original_plan["qualification"],
                  boundaries=original_plan["boundaries"],parent=parent["sha256"],first=sha(TRAIN/"first/seal.json"),
                  combined="jointPlan changes take precedence; otherwise first",joint=sha(HERE/"joint-registration.json"))
        write(HERE/"wave9-plan.json",plan)


if __name__ == "__main__":
    run()
