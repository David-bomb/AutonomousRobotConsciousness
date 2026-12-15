"""Продолжение неповреждённой адаптивной ветви и независимый повтор контрольной ветви."""
import json
import os
from pathlib import Path
from unittest.mock import patch
import zipfile

from resume_distance import ROOT, REPAIR, ADAPT, PARENT, durable_copy, pinned_modules, read, sha

REPLICA=PARENT.with_name(PARENT.name+"-r2")
LABEL="recovery-control-r2"


def state_check(path):
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Invalid checkpoint: {path}")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Checkpoint CRC: {path}")


def main():
    import torch
    from protocol import course
    frontier,night=pinned_modules()
    if (ROOT/"verified-target.json").exists():
        return
    differences=read(REPAIR/"replay-discrepancy.json")
    assert differences["exact_resume_rejected"] and differences["first_ride_difference"]["group"]==96
    registration=dict(source=sha(ROOT/"family-frontier/registration.json"),original_branch=PARENT.name,
        original_credits=[65536,131072,196608,262144,327680,393216],loss_of_state_after_commands=438311,
        replacement=REPLICA.name,origin="same frozen E-0102 donor",seed=95002,parameters="unchanged",
        rule="keep original fixed results; report independent repeat for full comparison. Adaptive continues its saved optimizer.",
        discrepancy=sha(REPAIR/"replay-discrepancy.json"))
    course.register(REPAIR/"replica-registration.json",registration)
    source=REPAIR/"matched-replay"
    if not (REPAIR/"adopted.json").exists():
        state_check(source/"state.pt")
        checkpoint=torch.load(source/"state.pt",weights_only=False,map_location="cpu")
        progress=read(source/"progress.json")
        assert checkpoint["commands"]==progress["commands"]>=65536 and progress["budget"]==65536
        assert checkpoint["tape"]==(source/"groups.jsonl").stat().st_size
        assert not (source/"65536/dev").exists()
        frozen=torch.load(source/"65536/weights.pt",weights_only=True,map_location="cpu")["state"]
        assert all(torch.equal(v,frozen[k]) for k,v in checkpoint["net"].items())
        records=0
        with (source/"groups.jsonl").open(encoding="utf-8") as tape:
            for i,line in enumerate(tape,1):
                group=json.loads(line)
                assert i==group["group"] and all("train" in r["name"] for r in group["rides"])
                records+=sum(len(r["commands"]) for r in group["rides"])
        assert records==progress["commands"] and i==checkpoint["groups"]
        for n in ("state.pt","progress.json","groups.jsonl"):
            durable_copy(source/n,REPLICA/n)
        course.register(REPAIR/"adopted.json",dict(commands=records,groups=i,state=sha(source/"state.pt"),
                       tape=sha(source/"groups.jsonl"),dev_evaluations_before_adoption=0))
    adaptive_anchor=REPAIR/"retained"/ADAPT.name/"393216"/"state.pt"
    if not adaptive_anchor.exists():
        state_check(ADAPT/"state.pt")
        state=torch.load(ADAPT/"state.pt",weights_only=False,map_location="cpu")
        receipt=read(ADAPT/"393216/summary.json")
        frozen=torch.load(ADAPT/"393216/weights.pt",weights_only=True,map_location="cpu")["state"]
        assert state["commands"]==receipt["commands"] and all(torch.equal(v,frozen[k]) for k,v in state["net"].items())
        durable_copy(ADAPT/"state.pt",adaptive_anchor)
    original_key=night.key
    def resolved(cfg):
        return REPLICA.name if cfg.get("course")=="family-fixed" else original_key(cfg)
    execute=frontier.run
    def retain(cfg,*args):
        actual=dict(cfg,replicate=LABEL) if cfg["course"]=="family-fixed" else cfg
        outcome=execute(actual,*args)
        branch=ROOT/"runs"/resolved(actual)
        path=REPAIR/"retained"/branch.name/str(cfg["budget"])/"state.pt"
        if not path.exists() and read(branch/"progress.json")["commands"]==outcome["commands"]:
            state_check(branch/"state.pt")
            durable_copy(branch/"state.pt",path)
        return outcome
    original_save=night.save_state
    def synced(path,learner,scheduler,history,groups,tape,elapsed):
        with tape.open("ab") as stream:
            os.fsync(stream.fileno())
        original_save(path,learner,scheduler,history,groups,tape,elapsed)
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())
    with patch.object(night,"save_state",synced),patch.object(night,"key",resolved),patch.object(frontier,"key",resolved),patch.object(frontier,"run",retain):
        frontier.main()


if __name__=="__main__":
    main()
