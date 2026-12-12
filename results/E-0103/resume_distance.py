"""Детерминированное восстановление курса после порчи последнего checkpoint. Запуск из корня лаборатории."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parent
REPAIR=ROOT/"recovery-distance-20261211"
PARENT=ROOT/"runs/grpo-g4-grpo-s95002-family-fixed"
ADAPT=ROOT/"runs/grpo-g4-grpo-s95002-family-frontier"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pinned_modules():
    from protocol import course
    reg=read(ROOT/"family-frontier/registration.json")
    files={}
    for name,h in reg["sources"].items():
        candidates=[ROOT/name,*sorted(ROOT.glob("implementation-*/"+name))]
        files[name]=next(p for p in candidates if sha(p)==h)
    # Compile registered bytes under canonical module names so old pickles and data paths still resolve.
    for name in ("measure","objectives","night","family_report","frontier_data","frontier"):
        module=types.ModuleType(name)
        module.__file__=str(ROOT/(name+".py"))
        sys.modules[name]=module
        exec(compile(files[name+".py"].read_bytes(),module.__file__,"exec"),module.__dict__)
    frontier=sys.modules["frontier"]
    original_digest=frontier.digest
    def executed_digest(path):
        path=Path(path)
        if path.parent==ROOT and path.name in files:
            path=files[path.name]
        return original_digest(path)
    frontier.digest=executed_digest
    course.register(REPAIR/"sources.json",{k:dict(path=v.relative_to(ROOT).as_posix(),sha256=sha(v)) for k,v in files.items()})
    return frontier,sys.modules["night"]


def durable_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(".copying")
    with source.open("rb") as a, temporary.open("wb") as b:
        shutil.copyfileobj(a,b)
        b.flush()
        os.fsync(b.fileno())
    if sha(temporary)!=sha(source):
        raise IOError(f"Copy mismatch: {source}")
    temporary.replace(target)


def restore_fixed(frontier,night):
    from protocol import SEED,course
    import torch
    original=PARENT/"state.pt"
    archive=REPAIR/"as-found"
    archive.mkdir(parents=True,exist_ok=True)
    for name in ("state.pt","progress.json","groups.jsonl"):
        if not (archive/name).exists():
            durable_copy(PARENT/name,archive/name)
    if zipfile.is_zipfile(original):
        if not (REPAIR/"verified-recovery.json").exists():
            raise RuntimeError("Unexpected valid checkpoint without a recovery receipt")
        return
    assert not any((archive/"state.pt").read_bytes()) and not any((archive/"progress.json").read_bytes())
    tape=archive/"groups.jsonl"
    groups=0
    with tape.open("rb") as stream:
        for line in stream:
            g=json.loads(line)
            groups+=1
            assert g["group"]==groups
    cap=g["commands"]
    assert sha(tape)==sha(PARENT/"groups.jsonl")
    bank=read(ROOT/"train-pools.json")
    bank.update(read(ROOT/"family-frontier/train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    replay=REPAIR/"matched-replay"
    windows=sorted((int(p.parent.name) for p in PARENT.glob("*/summary.json")))
    assert windows and max(windows)<cap
    exact={}
    def compare_weights(model,weights,folder):
        frozen=PARENT/folder.name/"weights.pt"
        if frozen.exists():
            expected=torch.load(frozen,weights_only=True,map_location="cpu")["state"]
            assert all(torch.equal(v.cpu(),expected[k]) for k,v in model.state_dict().items()),f"Frozen tensor mismatch at {folder.name}"
        return dict(recovery_only=True,compared_saved_tensors=frozen.exists())
    def record(folder,label,info):
        with (REPAIR/"events.jsonl").open("a",encoding="utf-8") as f:
            print(json.dumps(dict(folder=str(folder),event=label,**info)),file=f)
        print(label,folder.name,info.get("commands"),flush=True)
    with patch.object(night,"key",return_value=replay),patch.object(night,"event",record),patch.object(night,"measure",compare_weights):
        for b in [*windows,cap]:
            cfg=read(PARENT/str(b)/"summary.json")["config"] if b in windows else dict(read(PARENT/str(windows[-1])/"summary.json")["config"],budget=b)
            outcome=night.run(cfg,bank,rows,frontier.FamilySchedule)
            if b in windows:
                frozen=PARENT/str(b)/"weights.pt"
                got=torch.load(replay/str(b)/"weights.pt",weights_only=True,map_location="cpu")["state"]
                old=torch.load(frozen,weights_only=True,map_location="cpu")["state"]
                assert all(torch.equal(v,old[k]) for k,v in got.items())
                exact[str(b)]=sha(frozen)
                if not (REPAIR/"block-states"/str(b)/"state.pt").exists() and outcome["commands"]==read(replay/"progress.json")["commands"]:
                    durable_copy(replay/"state.pt",REPAIR/"block-states"/str(b)/"state.pt")
    # Require physical commands, raw rewards, draws, gradients and optimizer counters to match every logged group.
    with tape.open("rb") as a,(replay/"groups.jsonl").open("rb") as b:
        for i,(l,r) in enumerate(zip(a,b,strict=True),1):
            if json.loads(l)!=json.loads(r):
                raise ValueError(f"Group replay mismatch at {i}")
    state=torch.load(replay/"state.pt",weights_only=False,map_location="cpu")
    assert state["commands"]==cap and state["groups"]==groups and state["tape"]==tape.stat().st_size
    receipt=dict(last_commands=cap,groups=groups,tape=sha(tape),restored=sha(replay/"state.pt"),
                 exact_tensors_by_budget=exact,damaged_state=sha(archive/"state.pt"),
                 recovery_physical_commands=cap,recovery_dev_runs=0)
    course.register(REPAIR/"verified-recovery.json",receipt)
    durable_copy(replay/"state.pt",original)
    durable_copy(replay/"progress.json",PARENT/"progress.json")
    print("Restored and verified",cap,groups,flush=True)


def main():
    REPAIR.mkdir(exist_ok=True)
    frontier,night=pinned_modules()
    restore_fixed(frontier,night)
    actual=frontier.run
    def run_and_retain(cfg,*args):
        outcome=actual(cfg,*args)
        branch=ROOT/"runs"/night.key(cfg)
        destination=REPAIR/"retained"/branch.name/str(cfg["budget"])/"state.pt"
        if not destination.exists() and read(branch/"progress.json")["commands"]==outcome["commands"]:
            durable_copy(branch/"state.pt",destination)
        return outcome
    with patch.object(frontier,"run",run_and_retain):
        frontier.main()


if __name__=="__main__":
    main()
